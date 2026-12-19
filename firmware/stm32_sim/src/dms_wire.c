/* DEPRECATED PROTOCOL (DMS-04): Bản mô phỏng cũ (16-byte payload, thiếu flags/delta_x) KHÔNG
 * tương thích với src/dms/stm32_bridge.py. Chuẩn giao thức duy nhất đang dùng là Wire v1
 * (type=0x10/0x11, 19B) tại firmware/stm32_arduino/DMS_Node/DMS_Node.ino. */
#include "dms_wire.h"
#include <string.h>

uint16_t dms_wire_crc16(const uint8_t *data, size_t len) {
    uint16_t crc = 0xffffu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint16_t)data[i] << 8;
        for (unsigned j = 0; j < 8; ++j) {
            uint16_t high = crc & 0x8000u;
            crc = (uint16_t)(crc << 1);
            if (high) crc ^= 0x1021u;
        }
    }
    return crc;
}

static void u16put(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static uint16_t u16get(const uint8_t *p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
static int16_t i16get(const uint8_t *p) {
    uint16_t v = u16get(p);
    return (int16_t)(v >= 32768u ? (int32_t)v - 65536 : (int32_t)v);
}

size_t dms_wire_encode(const dms_telemetry_t *v, uint8_t out[DMS_WIRE_MAX_FRAME]) {
    out[0] = DMS_WIRE_MAGIC0; out[1] = DMS_WIRE_MAGIC1;
    out[2] = DMS_WIRE_VERSION; out[3] = DMS_WIRE_TELEMETRY;
    out[4] = (uint8_t)v->sequence; out[5] = DMS_WIRE_PAYLOAD;
    out[6] = (uint8_t)v->sequence; out[7] = (uint8_t)(v->sequence >> 8);
    out[8] = (uint8_t)(v->sequence >> 16); out[9] = (uint8_t)(v->sequence >> 24);
    out[10] = v->state; out[11] = v->level;
    u16put(out + 12, v->ear_milli); u16put(out + 14, v->mar_milli);
    u16put(out + 16, (uint16_t)v->pitch_centi); u16put(out + 18, (uint16_t)v->yaw_centi);
    u16put(out + 20, (uint16_t)v->roll_centi);
    u16put(out + 22, dms_wire_crc16(out + 2, 20));
    return 24;
}

void dms_wire_parser_init(dms_wire_parser_t *p) { memset(p, 0, sizeof(*p)); }
static void discard(dms_wire_parser_t *p, size_t n) {
    p->used -= n;
    memmove(p->buffer, p->buffer + n, p->used);
}

bool dms_wire_feed(dms_wire_parser_t *p, uint8_t byte, uint32_t now, dms_telemetry_t *out) {
    if (p->used && (uint32_t)(now - p->last_byte_ms) >= 250u) {
        p->used = 0;
        ++p->partial_timeouts;
    }
    p->last_byte_ms = now;
    if (p->used == sizeof(p->buffer)) discard(p, 1);
    p->buffer[p->used++] = byte;
    for (;;) {
        if (!p->used) return false;
        if (p->buffer[0] != DMS_WIRE_MAGIC0) { discard(p, 1); continue; }
        if (p->used < 2) return false;
        if (p->buffer[1] != DMS_WIRE_MAGIC1) { discard(p, 1); continue; }
        if (p->used < 6) return false;
        if (p->buffer[2] != DMS_WIRE_VERSION || p->buffer[5] > DMS_WIRE_MAX_PAYLOAD) {
            ++p->invalid_frames;
            discard(p, 1); continue;
        }
        size_t total = 8u + p->buffer[5];
        if (p->used < total) return false;
        if (dms_wire_crc16(p->buffer + 2, total - 4) != u16get(p->buffer + total - 2)) {
            ++p->crc_errors;
            discard(p, 1); continue;
        }
        bool valid = p->buffer[3] == DMS_WIRE_TELEMETRY && p->buffer[5] == DMS_WIRE_PAYLOAD;
        if (valid) {
            const uint8_t *v = p->buffer + 6;
            out->sequence = (uint32_t)v[0] | ((uint32_t)v[1] << 8) | ((uint32_t)v[2] << 16) | ((uint32_t)v[3] << 24);
            out->state = v[4]; out->level = v[5];
            out->ear_milli = u16get(v + 6); out->mar_milli = u16get(v + 8);
            out->pitch_centi = i16get(v + 10); out->yaw_centi = i16get(v + 12); out->roll_centi = i16get(v + 14);
            valid = p->buffer[4] == (uint8_t)out->sequence && out->state <= 6 && out->level <= 3 &&
                    out->ear_milli <= 2000 && out->mar_milli <= 3000;
        }
        discard(p, total);
        if (valid) return true;
        ++p->invalid_frames;
    }
}
