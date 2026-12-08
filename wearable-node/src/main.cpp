#include <Arduino.h>
#include <ArduinoBLE.h>
#include <Arduino_BMI270_BMM150.h>
#include <PDM.h>
#include <cstring>
#include <Wire.h>
#include <SparkFun_Bio_Sensor_Hub_Library.h>


// BLE service and characteristics
BLEService sensorService("180C");

BLEStringCharacteristic dataCharacteristic(
    "2A56",
    BLERead | BLENotify,
    100
);

BLEStringCharacteristic ppgCharacteristic(
    "2A57",
    BLERead | BLENotify,
    100
);

// Audio notification payload:
//   4 bytes: timestamp in milliseconds
//   2 bytes: number of PCM8 samples
//   1 byte:  encoding (1 = signed PCM8)
//   N bytes: signed 8-bit PCM samples
BLECharacteristic audioCharacteristic(
    "2A58",
    BLERead | BLENotify,
    244
);


// PPG configuration
constexpr int BIO_RESET_PIN = 3;
constexpr int BIO_MFIO_PIN = 2;
constexpr unsigned long PPG_INTERVAL_MS = 20;

SparkFun_Bio_Sensor_Hub bioHub(
    BIO_RESET_PIN,
    BIO_MFIO_PIN
);

bioData biometric_data;
unsigned long last_ppg_send_time = 0;
bool bio_sensor_available = false;


// IMU configuration
float x;
float y;
float z;
float gx;
float gy;
float gz;

unsigned long last_imu_send_time = 0;
const unsigned long IMU_INTERVAL_MS = 20;


// Audio configuration
constexpr int SAMPLE_RATE = 16000;
constexpr int BUFFER_SIZE = 512;

// A larger ring absorbs short BLE scheduling delays.
constexpr int AUDIO_BLOCK_COUNT = 8;

// Keep each notification below the 244-byte characteristic limit.
constexpr uint16_t AUDIO_NOTIFY_SAMPLES = 180;
constexpr uint8_t AUDIO_ENCODING_PCM8 = 1;
constexpr uint8_t AUDIO_HEADER_SIZE = 7;

int16_t audio_blocks[
    AUDIO_BLOCK_COUNT
][BUFFER_SIZE];

uint16_t audio_block_counts[
    AUDIO_BLOCK_COUNT
];

uint32_t audio_block_timestamps[
    AUDIO_BLOCK_COUNT
];

int16_t discard_buffer[BUFFER_SIZE];

volatile uint8_t audio_write_index = 0;
volatile uint8_t audio_read_index = 0;
volatile uint8_t audio_ready_blocks = 0;
volatile uint16_t audio_read_offset = 0;
volatile uint32_t dropped_audio_blocks = 0;

volatile bool audio_streaming_enabled = false;
volatile bool ble_streaming_enabled = false;


void reset_audio_ring() {
    noInterrupts();

    audio_write_index = 0;
    audio_read_index = 0;
    audio_ready_blocks = 0;
    audio_read_offset = 0;
    dropped_audio_blocks = 0;

    interrupts();
}


// PDM microphone callback.
void onPDMdata() {
    int bytes_available = PDM.available();

    if (bytes_available <= 0) {
        return;
    }

    int samples_available = (
        bytes_available / sizeof(int16_t)
    );

    if (samples_available > BUFFER_SIZE) {
        samples_available = BUFFER_SIZE;
    }

    if (!audio_streaming_enabled) {
        PDM.read(
            discard_buffer,
            samples_available * sizeof(int16_t)
        );
        return;
    }

    if (audio_ready_blocks < AUDIO_BLOCK_COUNT) {
        PDM.read(
            audio_blocks[audio_write_index],
            samples_available * sizeof(int16_t)
        );

        audio_block_counts[audio_write_index] = (
            samples_available
        );

        audio_block_timestamps[audio_write_index] = millis();

        audio_write_index = (
            audio_write_index + 1
        ) % AUDIO_BLOCK_COUNT;

        audio_ready_blocks++;
    } else {
        PDM.read(
            discard_buffer,
            samples_available * sizeof(int16_t)
        );

        dropped_audio_blocks++;
    }
}


void update_stream_state() {
    bool subscribed = audioCharacteristic.subscribed();

    if (subscribed && !audio_streaming_enabled) {
        reset_audio_ring();
    }

    audio_streaming_enabled = subscribed;
    ble_streaming_enabled = BLE.connected();
}


void send_audio_frame() {
    if (
        !audio_streaming_enabled
        || !audioCharacteristic.subscribed()
    ) {
        return;
    }

    int16_t local_samples[AUDIO_NOTIFY_SAMPLES];
    uint16_t local_count = 0;
    uint32_t timestamp = 0;

    noInterrupts();

    if (audio_ready_blocks == 0) {
        interrupts();
        return;
    }

    uint16_t block_count = (
        audio_block_counts[audio_read_index]
    );

    if (audio_read_offset >= block_count) {
        audio_read_offset = 0;
        audio_read_index = (
            audio_read_index + 1
        ) % AUDIO_BLOCK_COUNT;
        audio_ready_blocks--;

        interrupts();
        return;
    }

    uint16_t remaining = (
        block_count - audio_read_offset
    );

    local_count = min(
        remaining,
        AUDIO_NOTIFY_SAMPLES
    );

    memcpy(
        local_samples,
        &audio_blocks[audio_read_index][audio_read_offset],
        local_count * sizeof(int16_t)
    );

    timestamp = (
        audio_block_timestamps[audio_read_index]
        + static_cast<uint32_t>(
            audio_read_offset * 1000ULL / SAMPLE_RATE
        )
    );

    audio_read_offset += local_count;

    if (audio_read_offset >= block_count) {
        audio_read_offset = 0;
        audio_read_index = (
            audio_read_index + 1
        ) % AUDIO_BLOCK_COUNT;
        audio_ready_blocks--;
    }

    interrupts();

    uint8_t payload[
        AUDIO_HEADER_SIZE + AUDIO_NOTIFY_SAMPLES
    ];

    memcpy(payload, &timestamp, sizeof(timestamp));
    memcpy(payload + 4, &local_count, sizeof(local_count));
    payload[6] = AUDIO_ENCODING_PCM8;

    for (uint16_t i = 0; i < local_count; i++) {
        // Quantize int16 PCM to signed PCM8 for BLE bandwidth.
        int16_t sample = local_samples[i] >> 8;
        payload[AUDIO_HEADER_SIZE + i] = (
            static_cast<uint8_t>(
                static_cast<int8_t>(sample)
            )
        );
    }

    audioCharacteristic.writeValue(
        payload,
        AUDIO_HEADER_SIZE + local_count
    );
}


void send_imu_sample() {
    if (!ble_streaming_enabled) {
        return;
    }

    if (
        !IMU.accelerationAvailable()
        || !IMU.gyroscopeAvailable()
    ) {
        return;
    }

    unsigned long now = millis();

    if (
        now - last_imu_send_time
        < IMU_INTERVAL_MS
    ) {
        return;
    }

    last_imu_send_time = now;

    IMU.readAcceleration(x, y, z);
    IMU.readGyroscope(gx, gy, gz);

    char payload[100];

    snprintf(
        payload,
        sizeof(payload),
        "%lu,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f",
        now,
        x,
        y,
        z,
        gx,
        gy,
        gz
    );

    dataCharacteristic.writeValue(payload);
}


void send_ppg_sample() {
    if (
        !ble_streaming_enabled
        || !bio_sensor_available
    ) {
        return;
    }

    unsigned long now = millis();

    if (
        now - last_ppg_send_time
        < PPG_INTERVAL_MS
    ) {
        return;
    }

    last_ppg_send_time = now;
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


void setup() {
    // Serial is diagnostic only. Audio no longer uses USB Serial.
    Serial.begin(115200);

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

    if (!IMU.begin()) {
        Serial.println("IMU initialization failed");

        while (true) {
            delay(1000);
        }
    }

    if (!BLE.begin()) {
        Serial.println("BLE initialization failed");

        while (true) {
            delay(1000);
        }
    }

    BLE.setLocalName("NanoBLE");
    BLE.setAdvertisedService(sensorService);

    sensorService.addCharacteristic(dataCharacteristic);
    sensorService.addCharacteristic(ppgCharacteristic);
    sensorService.addCharacteristic(audioCharacteristic);

    BLE.addService(sensorService);
    BLE.advertise();

    PDM.onReceive(onPDMdata);

    if (!PDM.begin(1, SAMPLE_RATE)) {
        Serial.println(
            "PDM microphone initialization failed"
        );

        while (true) {
            delay(1000);
        }
    }

    PDM.setGain(10);

    audio_streaming_enabled = false;
    ble_streaming_enabled = false;

    Serial.println("IMU_READY");
    Serial.println("PPG_READY");
    Serial.println("AUDIO_BLE_READY");
    Serial.println("WAITING_FOR_BLE_CONNECTION");
}


void loop() {
    BLE.poll();

    update_stream_state();
    send_imu_sample();
    send_ppg_sample();
    send_audio_frame();

    delay(1);
}
