#include <Arduino.h>
#include <ArduinoBLE.h>
#include <Arduino_BMI270_BMM150.h>
#include <PDM.h>
#include <cstring>
#include <Wire.h>
#include <SparkFun_Bio_Sensor_Hub_Library.h>


// BLE service and characteristics
BLEService sensorService("180C");

BLECharacteristic dataCharacteristic(
    "2A56",
    BLERead | BLENotify,
    16
);

BLECharacteristic ppgCharacteristic(
    "2A57",
    BLERead | BLENotify,
    21
);

// Audio notification payload:
//   4 bytes: timestamp in milliseconds
//   2 bytes: number of samples
//   1 byte:  encoding (2 = IMA ADPCM)
//   2 bytes: initial predictor
//   1 byte:  initial step index
//   N bytes: packed ADPCM nibbles
BLECharacteristic audioCharacteristic(
    "2A58",
    BLERead | BLENotify,
    244
);


// PPG configuration
constexpr int BIO_RESET_PIN = 3;
constexpr int BIO_MFIO_PIN = 2;
constexpr unsigned long PPG_INTERVAL_MS = 40;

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

constexpr float ACCELERATION_SCALE = 1000.0f;
constexpr float GYROSCOPE_SCALE = 10.0f;


// Audio configuration
constexpr int SAMPLE_RATE = 16000;
constexpr int BUFFER_SIZE = 512;

// A larger ring absorbs short BLE scheduling delays.
constexpr int AUDIO_BLOCK_COUNT = 8;

// Keep each notification below the 244-byte characteristic limit.
constexpr uint16_t AUDIO_NOTIFY_SAMPLES = 360;
constexpr uint8_t AUDIO_ENCODING_IMA_ADPCM = 2;
constexpr uint8_t AUDIO_HEADER_SIZE = 10;

const int8_t IMA_INDEX_TABLE[16] = {
    -1, -1, -1, -1, 2, 4, 6, 8,
    -1, -1, -1, -1, 2, 4, 6, 8,
};

const int IMA_STEP_TABLE[89] = {
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21,
    23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66,
    73, 80, 88, 97, 107, 118, 130, 143, 157, 173,
    190, 209, 230, 253, 279, 307, 337, 371, 408, 449,
    494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166,
    1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749,
    3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484,
    7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899,
    15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794,
    32767,
};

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
        AUDIO_HEADER_SIZE
        + ((AUDIO_NOTIFY_SAMPLES + 1) / 2)
    ];

    int16_t predictor = local_samples[0];
    uint8_t step_index = 0;

    memcpy(payload, &timestamp, sizeof(timestamp));
    memcpy(payload + 4, &local_count, sizeof(local_count));
    payload[6] = AUDIO_ENCODING_IMA_ADPCM;
    memcpy(payload + 7, &predictor, sizeof(predictor));
    payload[9] = step_index;

    uint16_t encoded_bytes = (
        local_count > 0
        ? ((local_count - 1 + 1) / 2)
        : 0
    );

    memset(
        payload + AUDIO_HEADER_SIZE,
        0,
        encoded_bytes
    );

    for (uint16_t i = 1; i < local_count; i++) {
        int difference = local_samples[i] - predictor;
        int step = IMA_STEP_TABLE[step_index];
        uint8_t code = 0;

        if (difference < 0) {
            code = 8;
            difference = -difference;
        }

        if (difference >= step) {
            code |= 4;
            difference -= step;
        }

        if (difference >= (step >> 1)) {
            code |= 2;
            difference -= step >> 1;
        }

        if (difference >= (step >> 2)) {
            code |= 1;
        }

        int reconstructed = step >> 3;

        if (code & 4) reconstructed += step;
        if (code & 2) reconstructed += step >> 1;
        if (code & 1) reconstructed += step >> 2;

        if (code & 8) {
            predictor -= reconstructed;
        } else {
            predictor += reconstructed;
        }

        predictor = constrain(
            predictor,
            -32768,
            32767
        );

        step_index += IMA_INDEX_TABLE[code];
        step_index = constrain(
            step_index,
            0,
            88
        );

        uint16_t nibble_index = i - 1;
        uint16_t byte_index = nibble_index / 2;

        if (nibble_index % 2 == 0) {
            payload[AUDIO_HEADER_SIZE + byte_index] |= code;
        } else {
            payload[AUDIO_HEADER_SIZE + byte_index] |= (
                code << 4
            );
        }
    }

    audioCharacteristic.writeValue(
        payload,
        AUDIO_HEADER_SIZE + encoded_bytes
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

    int16_t values[6] = {
        static_cast<int16_t>(constrain(
            lround(x * ACCELERATION_SCALE),
            -32768L,
            32767L
        )),
        static_cast<int16_t>(constrain(
            lround(y * ACCELERATION_SCALE),
            -32768L,
            32767L
        )),
        static_cast<int16_t>(constrain(
            lround(z * ACCELERATION_SCALE),
            -32768L,
            32767L
        )),
        static_cast<int16_t>(constrain(
            lround(gx * GYROSCOPE_SCALE),
            -32768L,
            32767L
        )),
        static_cast<int16_t>(constrain(
            lround(gy * GYROSCOPE_SCALE),
            -32768L,
            32767L
        )),
        static_cast<int16_t>(constrain(
            lround(gz * GYROSCOPE_SCALE),
            -32768L,
            32767L
        )),
    };

    uint8_t payload[4 + sizeof(values)];
    memcpy(payload, &now, sizeof(now));
    memcpy(payload + 4, values, sizeof(values));

    dataCharacteristic.writeValue(
        payload,
        sizeof(payload)
    );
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

    uint32_t timestamp = now;
    uint16_t heart_rate = biometric_data.heartRate;
    uint16_t spo2 = biometric_data.oxygen;
    uint8_t confidence = biometric_data.confidence;
    uint8_t status = biometric_data.status;
    uint32_t ir_led = biometric_data.irLed;
    uint32_t red_led = biometric_data.redLed;
    int16_t r_value_x100 = static_cast<int16_t>(constrain(
        lround(biometric_data.rValue * 100.0f),
        -32768L,
        32767L
    ));
    uint8_t extended_status = biometric_data.extStatus;

    uint8_t payload[21];
    uint8_t *cursor = payload;

    memcpy(cursor, &timestamp, sizeof(timestamp));
    cursor += sizeof(timestamp);
    memcpy(cursor, &heart_rate, sizeof(heart_rate));
    cursor += sizeof(heart_rate);
    memcpy(cursor, &spo2, sizeof(spo2));
    cursor += sizeof(spo2);
    memcpy(cursor, &confidence, sizeof(confidence));
    cursor += sizeof(confidence);
    memcpy(cursor, &status, sizeof(status));
    cursor += sizeof(status);
    memcpy(cursor, &ir_led, sizeof(ir_led));
    cursor += sizeof(ir_led);
    memcpy(cursor, &red_led, sizeof(red_led));
    cursor += sizeof(red_led);
    memcpy(cursor, &r_value_x100, sizeof(r_value_x100));
    cursor += sizeof(r_value_x100);
    memcpy(cursor, &extended_status, sizeof(extended_status));

    ppgCharacteristic.writeValue(
        payload,
        sizeof(payload)
    );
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

    // Request a short connection interval for the combined audio/IMU/PPG
    // notification workload. Values are in 1.25 ms units.
    BLE.setConnectionInterval(6, 12);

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
