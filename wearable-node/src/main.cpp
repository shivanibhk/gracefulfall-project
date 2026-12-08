#include <Arduino.h>
#include <ArduinoBLE.h>
#include <Arduino_BMI270_BMM150.h>
#include <PDM.h>
#include <cstring>
#include <Wire.h>
#include <SparkFun_Bio_Sensor_Hub_Library.h>
#include <math.h>
#include "tiny_model.h"

// Pipeline D (on-device fallback when BLE is disconnected)
constexpr int PIPE_D_WINDOW = 150;        // 3.0 s @ 50 Hz (IMU_INTERVAL_MS = 20)
constexpr int PIPE_D_STRIDE = 50;         // Run inference every 1.0 s
constexpr float PIPE_D_THRESHOLD = 0.5f;  // Adjust after live testing
constexpr float RAD_TO_DEG_F = 57.2957795f;

float pd_ax[PIPE_D_WINDOW];
float pd_ay[PIPE_D_WINDOW];
float pd_az[PIPE_D_WINDOW];
float pd_amag[PIPE_D_WINDOW];
float pd_gmag[PIPE_D_WINDOW];
int pd_head = 0;
int pd_count = 0;
int pd_since_infer = 0;
unsigned long fall_led_until_ms = 0;

// BLE IMU configuration
BLEService sensorService("180C");

BLEStringCharacteristic dataCharacteristic(
    "2A56",
    BLERead | BLENotify,
    100
);

// PPG/biometric data has its own BLE characteristic. Do not print it to USB
// Serial because USB Serial carries binary audio frames.
BLEStringCharacteristic ppgCharacteristic(
    "2A57",
    BLERead | BLENotify,
    100
);

constexpr int BIO_RESET_PIN = 3;
constexpr int BIO_MFIO_PIN = 2;
constexpr unsigned long PPG_INTERVAL_MS = 20;

SparkFun_Bio_Sensor_Hub bioHub(BIO_RESET_PIN, BIO_MFIO_PIN);
bioData biometric_data;
unsigned long last_ppg_send_time = 0;
bool bio_sensor_available = false;

float x;
float y;
float z;

float gx;
float gy;
float gz;

unsigned long last_imu_send_time = 0;

const unsigned long IMU_INTERVAL_MS = 20;


// Audio configuration
const int SAMPLE_RATE = 16000;
const int BUFFER_SIZE = 512;

const int AUDIO_BLOCK_COUNT = 4;

int16_t audio_blocks[
    AUDIO_BLOCK_COUNT
][BUFFER_SIZE];

uint16_t audio_block_counts[
    AUDIO_BLOCK_COUNT
];

int16_t discard_buffer[BUFFER_SIZE];

volatile uint8_t audio_write_index = 0;
volatile uint8_t audio_read_index = 0;
volatile uint8_t audio_ready_blocks = 0;

volatile uint32_t dropped_audio_blocks = 0;


// Streaming control
volatile bool streaming_enabled = false;
volatile bool ble_streaming_enabled = false;


// Microphone interrupt callback
void onPDMdata() {
    int bytes_available = PDM.available();

    if (bytes_available <= 0) {
        return;
    }

    int samples_available =
        bytes_available / sizeof(int16_t);

    if (
        samples_available
        > BUFFER_SIZE
    ) {
        samples_available = BUFFER_SIZE;
    }

    /*
       Before START, consume and discard microphone data
       so the PDM buffer does not overflow.
    */
    if (!streaming_enabled) {
        PDM.read(
            discard_buffer,
            samples_available * sizeof(int16_t)
        );

        return;
    }

    /*
       Store the block if the ring buffer has space.
    */
    if (
        audio_ready_blocks
        < AUDIO_BLOCK_COUNT
    ) {
        PDM.read(
            audio_blocks[audio_write_index],
            samples_available * sizeof(int16_t)
        );

        audio_block_counts[
            audio_write_index
        ] = samples_available;

        audio_write_index =
            (
                audio_write_index + 1
            )
            % AUDIO_BLOCK_COUNT;

        audio_ready_blocks++;
    }

    /*
       If all blocks are full, discard this block.
    */
    else {
        PDM.read(
            discard_buffer,
            samples_available * sizeof(int16_t)
        );

        dropped_audio_blocks++;
    }
}


// Process commands sent from Python over USB
void process_host_commands() {
    static char command_buffer[32];
    static int command_length = 0;

    while (Serial.available() > 0) {
        char character = Serial.read();

        if (
            character == '\n'
            || character == '\r'
        ) {
            if (command_length == 0) {
                continue;
            }

            command_buffer[
                command_length
            ] = '\0';

            if (
                strcmp(
                    command_buffer,
                    "START"
                ) == 0
            ) {
                noInterrupts();

                audio_write_index = 0;
                audio_read_index = 0;
                audio_ready_blocks = 0;
                dropped_audio_blocks = 0;

                streaming_enabled = true;
                ble_streaming_enabled = true;

                interrupts();

                Serial.println(
                    "STREAM_STARTED"
                );
            }

            else if (
                strcmp(
                    command_buffer,
                    "STOP"
                ) == 0
            ) {
                noInterrupts();

                streaming_enabled = false;
                ble_streaming_enabled = false;
                audio_ready_blocks = 0;

                interrupts();

                Serial.println(
                    "STREAM_STOPPED"
                );
            }

            command_length = 0;
        }

        else if (
            command_length
            < sizeof(command_buffer) - 1
        ) {
            command_buffer[
                command_length
            ] = character;

            command_length++;
        }
    }
}


// Send one binary audio frame over USB Serial
void send_audio_frame() {
    if (!streaming_enabled) {
        return;
    }

    int16_t local_buffer[BUFFER_SIZE];
    int local_count;

    noInterrupts();

    if (audio_ready_blocks == 0) {
        interrupts();
        return;
    }

    local_count =
        audio_block_counts[audio_read_index];

    memcpy(
        local_buffer,
        audio_blocks[audio_read_index],
        local_count * sizeof(int16_t)
    );

    audio_read_index =
        (
            audio_read_index + 1
        )
        % AUDIO_BLOCK_COUNT;

    audio_ready_blocks--;

    interrupts();

    /*
       Binary frame format:

       2 bytes: magic number 0xA55A
       4 bytes: timestamp in milliseconds
       2 bytes: number of samples
       N bytes: signed 16-bit PCM samples
    */

    uint16_t magic = 0xA55A;
    uint32_t timestamp = millis();
    uint16_t count = local_count;

    Serial.write(
        reinterpret_cast<uint8_t*>(&magic),
        sizeof(magic)
    );

    Serial.write(
        reinterpret_cast<uint8_t*>(&timestamp),
        sizeof(timestamp)
    );

    Serial.write(
        reinterpret_cast<uint8_t*>(&count),
        sizeof(count)
    );

    Serial.write(
        reinterpret_cast<uint8_t*>(local_buffer),
        count * sizeof(int16_t)
    );
}

void update_pipeline_d(float ax, float ay, float az,
                       float gx, float gy, float gz,
                       unsigned long now) {
    // Write sample into ring buffer
    pd_ax[pd_head] = ax;
    pd_ay[pd_head] = ay;
    pd_az[pd_head] = az;
    pd_amag[pd_head] = sqrtf(ax * ax + ay * ay + az * az);
    pd_gmag[pd_head] = sqrtf(gx * gx + gy * gy + gz * gz);

    pd_head = (pd_head + 1) % PIPE_D_WINDOW;
    if (pd_count < PIPE_D_WINDOW) {
        pd_count++;
    }

    pd_since_infer++;
    if (pd_count < PIPE_D_WINDOW || pd_since_infer < PIPE_D_STRIDE) {
        return;
    }
    pd_since_infer = 0;

    // 1. Accel magnitude stats + gyro max across the 150-sample window
    float accel_min = pd_amag[0];
    float accel_max = pd_amag[0];
    float accel_sum = 0.0f;
    float gyro_max = 0.0f;

    for (int i = 0; i < PIPE_D_WINDOW; i++) {
        float a = pd_amag[i];
        if (a < accel_min) accel_min = a;
        if (a > accel_max) accel_max = a;
        accel_sum += a;

        if (pd_gmag[i] > gyro_max) gyro_max = pd_gmag[i];
    }

    float accel_mean = accel_sum / static_cast<float>(PIPE_D_WINDOW);

    float var_sum = 0.0f;
    for (int i = 0; i < PIPE_D_WINDOW; i++) {
        float diff = pd_amag[i] - accel_mean;
        var_sum += diff * diff;
    }
    float accel_std = sqrtf(var_sum / static_cast<float>(PIPE_D_WINDOW));

    // 2. Orientation change (deg): angle between mean start vector and mean end vector
    constexpr int EDGE_N = 10;  // 0.2 s at start and end of window
    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    float ex = 0.0f, ey = 0.0f, ez = 0.0f;

    for (int k = 0; k < EDGE_N; k++) {
        int start_idx = (pd_head + k) % PIPE_D_WINDOW;  // pd_head is oldest sample
        int end_idx = (pd_head + PIPE_D_WINDOW - EDGE_N + k) % PIPE_D_WINDOW;
        sx += pd_ax[start_idx];
        sy += pd_ay[start_idx];
        sz += pd_az[start_idx];
        ex += pd_ax[end_idx];
        ey += pd_ay[end_idx];
        ez += pd_az[end_idx];
    }

    float s_norm = sqrtf(sx * sx + sy * sy + sz * sz);
    float e_norm = sqrtf(ex * ex + ey * ey + ez * ez);
    float orientation_change_deg = 0.0f;
    if (s_norm > 1e-6f && e_norm > 1e-6f) {
        float cos_theta = (sx * ex + sy * ey + sz * ez) / (s_norm * e_norm);
        cos_theta = fmaxf(-1.0f, fminf(1.0f, cos_theta));
        orientation_change_deg = acosf(cos_theta) * RAD_TO_DEG_F;
    }

    // 3. Pack features in exact tiny_model.h order and run MLP
    const float features[6] = {
        accel_min,
        accel_max,
        accel_mean,
        accel_std,
        gyro_max,
        orientation_change_deg
    };

    unsigned long t0 = micros();
    float prob = run_pipeline_d(features);
    unsigned long infer_us = micros() - t0;
    bool has_impact_or_freefall = (features[1] >= 2.2f) || (features[0] <= 0.55f);
    bool has_orientation_shift  = (features[5] >= 40.0f);

    bool fall_detected = has_impact_or_freefall && has_orientation_shift && (prob >= 0.70f);

    bool is_fall = (prob >= PIPE_D_THRESHOLD);
    if (is_fall) {
        fall_led_until_ms = now + 3000;  // Hold red LED for 3 s
    }

    // Safe Serial logging: ONLY when binary USB audio is NOT streaming
    if (!streaming_enabled) {
        Serial.print("PIPELINE_D,");
        Serial.println();
        Serial.println();
        Serial.print(now);
        Serial.print(",prob=");
        Serial.print(prob, 3);
        Serial.print(",fall=");
        Serial.print(is_fall ? 1 : 0);
        Serial.print(",infer_us=");
        Serial.println(infer_us);
    }
}


// Send one IMU sample over BLE
void send_imu_sample() {
    if (!IMU.accelerationAvailable() || !IMU.gyroscopeAvailable()) {
        return;
    }

    unsigned long now = millis();
    if (now - last_imu_send_time < IMU_INTERVAL_MS) {
        return;
    }
    last_imu_send_time = now;

    IMU.readAcceleration(x, y, z);
    IMU.readGyroscope(gx, gy, gz);

    bool ble_connected = BLE.connected();

    if (ble_connected && ble_streaming_enabled) {
        // Nominal mode: stream to Mac host (Pipelines B / C / E / F)
        pd_head = 0;
        pd_count = 0;
        pd_since_infer = 0;

        char payload[100];
        snprintf(
            payload,
            sizeof(payload),
            "%lu,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f",
            now, x, y, z, gx, gy, gz
        );
        dataCharacteristic.writeValue(payload);

        digitalWrite(LEDB, LOW);   // Blue ON = BLE connected
        digitalWrite(LEDG, HIGH);  // Green OFF
        digitalWrite(LEDR, HIGH);  // Red OFF
    } else {
        // Degraded mode: BLE disconnected -> run Pipeline D on Nano
        update_pipeline_d(x, y, z, gx, gy, gz, now);
        digitalWrite(LEDB, HIGH);  // Blue OFF
        bool alert_active = (now < fall_led_until_ms);
        digitalWrite(LEDR, alert_active ? LOW : HIGH);  // Red ON on fall alert
        digitalWrite(LEDG, alert_active ? HIGH : LOW);  // Green ON = Pipeline D active
    }
}


// Send one combined biometric/LED report over BLE at 4 Hz.
// Packet: timestamp,hr_bpm,spo2_pct,confidence,status,ir_led,red_led,r_value,ext_status
void send_ppg_sample() {
    if (!ble_streaming_enabled || !bio_sensor_available) {
        return;
    }

    unsigned long now = millis();
    if (now - last_ppg_send_time < PPG_INTERVAL_MS) {
        return;
    }
    last_ppg_send_time = now;

    // One FIFO read keeps the LED and biometric values from different reports
    // from being accidentally paired.
    biometric_data = bioHub.readSensorBpm();

    char payload[100];
    snprintf(
        payload,
        sizeof(payload),
        "%lu,%u,%u,%u,%u,%lu,%lu,%.2f,%u",
        now,
        biometric_data.heartRate,
        biometric_data.oxygen,
        biometric_data.confidence,
        biometric_data.status,
        biometric_data.irLed,
        biometric_data.redLed,
        biometric_data.rValue,
        biometric_data.extStatus
    );

    ppgCharacteristic.writeValue(payload);
}


// Setup
void setup() {
    // The Python audio receiver expects 921600 baud.
    Serial.begin(921600);

    pinMode(LEDR, OUTPUT);
    pinMode(LEDG, OUTPUT);
    pinMode(LEDB, OUTPUT);
    digitalWrite(LEDR, HIGH);
    digitalWrite(LEDG, HIGH);
    digitalWrite(LEDB, HIGH);

    while (
        !Serial
        && millis() < 3000
    ) {
        delay(10);
    }

    Wire.begin();

    int bio_status = bioHub.begin();
    if (bio_status != 0) {
        Serial.print("BIO_HUB_BEGIN_FAIL:");
        Serial.println(bio_status);
    } else {
        // MODE_TWO includes the extended biometric report.
        int bio_config_status = bioHub.configSensorBpm(2);
        if (bio_config_status != 0) {
            Serial.print("BIO_HUB_CONFIG_FAIL:");
            Serial.println(bio_config_status);
        } else {
            bioHub.setPulseWidth(411);
            bioHub.setSampleRate(400);
            bio_sensor_available = true;
            Serial.println("BIO_HUB_READY");
        }
    }


    // Initialize IMU
    if (!IMU.begin()) {
        Serial.println(
            "IMU initialization failed"
        );

        while (true) {
            delay(1000);
        }
    }


    // Initialize BLE
    if (!BLE.begin()) {
        Serial.println(
            "BLE initialization failed"
        );

        while (true) {
            delay(1000);
        }
    }

    BLE.setLocalName("NanoBLE");

    BLE.setAdvertisedService(
        sensorService
    );

    sensorService.addCharacteristic(
        dataCharacteristic
    );

    sensorService.addCharacteristic(
        ppgCharacteristic
    );

    BLE.addService(
        sensorService
    );

    BLE.advertise();


    // Initialize microphone
    PDM.onReceive(
        onPDMdata
    );

    if (!PDM.begin(1, SAMPLE_RATE)) {
        Serial.println(
            "PDM microphone initialization failed"
        );

        while (true) {
            delay(1000);
        }
    }

    PDM.setGain(10);

    streaming_enabled = false;
    ble_streaming_enabled = true;

    Serial.println("IMU_READY");
    Serial.println("AUDIO_READY");
    Serial.println("WAITING_FOR_START");
}



// Main loop
void loop() {
    BLE.poll();

    process_host_commands();

    send_imu_sample();

    send_ppg_sample();

    send_audio_frame();

    delay(1);
}
