#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <Servo.h>

// Blue Pill: UART1 PA9 TX / PA10 RX; OLED PB6 SCL / PB7 SDA.
static HardwareSerial Link(PA10, PA9);
static Adafruit_SSD1306 oled(128, 64, &Wire, -1);
static Servo motor;
static const uint8_t LED_PIN = PC13, BUZZER_PIN = PB0, SERVO_PIN = PA8;
static const uint8_t AI_TYPE = 0x10, STATUS_TYPE = 0x11, AI_LEN = 19;
static uint8_t buffer[40], used = 0, previous_payload[AI_LEN];
static uint32_t previous_sequence = 0, last_byte_ms = 0, last_packet_ms = 0, last_oled_ms = 0;
static bool has_previous = false, timed_out = false, servo_ok = false;
static uint8_t led_cmd = 0, buzzer_cmd = 0, servo_cmd = 90, oled_status = 0, error_code = 0;
static uint8_t state_value = 0, level_value = 0;

static uint16_t crc16(const uint8_t *p, size_t len) {
    uint16_t crc = 0xffff;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint16_t)p[i] << 8;
        for (uint8_t b = 0; b < 8; ++b) {
            bool top = crc & 0x8000;
            crc = (uint16_t)(crc << 1);
            if (top) crc ^= 0x1021;
        }
    }
    return crc;
}
static uint16_t read16(const uint8_t *p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
static uint32_t read32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static void put32(uint8_t *p, uint32_t n) {
    p[0] = (uint8_t)n; p[1] = (uint8_t)(n >> 8); p[2] = (uint8_t)(n >> 16); p[3] = (uint8_t)(n >> 24);
}
static void send_status(uint32_t sequence, uint8_t ack, uint8_t error) {
    uint8_t frame[18] = {0xa5, 0x5a, 1, STATUS_TYPE, (uint8_t)sequence, 10};
    put32(frame + 6, sequence);
    frame[10] = ack; frame[11] = led_cmd; frame[12] = buzzer_cmd;
    frame[13] = servo_cmd; frame[14] = oled_status; frame[15] = error;
    uint16_t crc = crc16(frame + 2, 14);
    frame[16] = (uint8_t)crc; frame[17] = (uint8_t)(crc >> 8);
    Link.write(frame, sizeof(frame));
}
static void apply_outputs(const uint8_t *p) {
    state_value = p[4]; level_value = p[5];
    bool face_valid = p[6] & 1;
    led_cmd = level_value > 0;
    buzzer_cmd = level_value >= 2;
    digitalWrite(LED_PIN, led_cmd ? LOW : HIGH); // PC13 board LED is commonly active-low.
    digitalWrite(BUZZER_PIN, buzzer_cmd ? HIGH : LOW); // active buzzer via driver.
    int16_t dx = (int16_t)read16(p + 17);
    if (face_valid && dx != 32767 && servo_ok) {
        servo_cmd = (uint8_t)constrain(90 + dx / 8, 45, 135);
        motor.write(servo_cmd);
    }
}
static void process_frame(const uint8_t *frame) {
    const uint8_t *p = frame + 6;
    uint8_t len = frame[5];
    if (frame[3] != AI_TYPE || len < 4) return;
    uint32_t sequence = read32(p);
    bool valid = len == AI_LEN && frame[4] == (uint8_t)sequence && p[4] <= 6 && p[5] <= 3 &&
        !(p[6] & 0xfe) && ((p[6] & 1) || (p[4] == 0 && p[5] == 0));
    if (!valid) { send_status(sequence, 0, 1); return; }
    if (has_previous && sequence == previous_sequence) {
        if (memcmp(previous_payload, p, AI_LEN) != 0) { send_status(sequence, 0, 1); return; }
        if (!timed_out) last_packet_ms = millis();
        send_status(sequence, 1, error_code);
        return;
    }
    memcpy(previous_payload, p, AI_LEN);
    previous_sequence = sequence; has_previous = true;
    last_packet_ms = millis(); timed_out = false;
    error_code = !servo_ok ? 4 : oled_status == 2 ? 3 : 0;
    apply_outputs(p);
    send_status(sequence, 1, error_code);
}
static void discard(uint8_t count) {
    used -= count;
    memmove(buffer, buffer + count, used);
}
static void feed(uint8_t byte) {
    uint32_t now = millis();
    if (used && (uint32_t)(now - last_byte_ms) >= 250) used = 0;
    last_byte_ms = now;
    if (used == sizeof(buffer)) discard(1);
    buffer[used++] = byte;
    for (;;) {
        if (!used) return;
        if (buffer[0] != 0xa5) { discard(1); continue; }
        if (used < 2) return;
        if (buffer[1] != 0x5a) { discard(1); continue; }
        if (used < 6) return;
        if (buffer[2] != 1 || buffer[5] > 32) { discard(1); continue; }
        uint8_t total = 8 + buffer[5];
        if (used < total) return;
        if (crc16(buffer + 2, total - 4) != read16(buffer + total - 2)) { discard(1); continue; }
        process_frame(buffer);
        discard(total);
    }
}

void setup() {
    pinMode(LED_PIN, OUTPUT); digitalWrite(LED_PIN, HIGH);
    pinMode(BUZZER_PIN, OUTPUT); digitalWrite(BUZZER_PIN, LOW);
    Link.begin(115200, SERIAL_8N1);
    Wire.setSDA(PB7); Wire.setSCL(PB6); Wire.begin();
    Wire.beginTransmission(0x3c);
    bool bus_ack = Wire.endTransmission() == 0;
    oled_status = bus_ack && oled.begin(SSD1306_SWITCHCAPVCC, 0x3c, true, false) ? 1 : 2;
    motor.attach(SERVO_PIN);
    servo_ok = motor.attached(); // STM32duino returns servo index 0 for the first servo.
    if (servo_ok) motor.write(servo_cmd);
    error_code = !servo_ok ? 4 : oled_status == 2 ? 3 : 0;
}

void loop() {
    while (Link.available()) feed((uint8_t)Link.read());
    uint32_t now = millis();
    if (has_previous && !timed_out && (uint32_t)(now - last_packet_ms) >= 1500) {
        timed_out = true; error_code = 2;
        led_cmd = 0; buzzer_cmd = 0;
        digitalWrite(LED_PIN, HIGH); digitalWrite(BUZZER_PIN, LOW);
        send_status(previous_sequence, 2, error_code); // Servo holds last commanded position.
    }
    if (oled_status == 1 && (uint32_t)(now - last_oled_ms) >= 500) {
        last_oled_ms = now;
        oled.clearDisplay(); oled.setTextSize(1); oled.setTextColor(SSD1306_WHITE);
        oled.setCursor(0, 0); oled.println("DMS TEST NODE");
        if (!has_previous || timed_out) oled.println("UART: NO LINK");
        else { oled.print("STATE: "); oled.println(state_value); oled.print("LEVEL: "); oled.println(level_value); }
        oled.print("SERVO CMD: "); oled.println(servo_cmd);
        oled.display();
    }
}
