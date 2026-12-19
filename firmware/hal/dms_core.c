#include "dms_core.h"

#include <string.h>

#define MAGIC_0 0xa5u
#define MAGIC_1 0x5au
#define VERSION 1u
#define TYPE_STATUS 1u
#define TYPE_ACK 2u
#define TYPE_CRASH 3u
#define FACE_VALID 1u

uint16_t dms_crc16(const uint8_t *data, size_t length) {
    uint16_t crc = 0xffffu;
    for (size_t i = 0; i < length; ++i) {
        crc ^= (uint16_t)data[i] << 8;
        for (unsigned bit = 0; bit < 8; ++bit) {
            uint16_t top = crc & 0x8000u;
            crc = (uint16_t)(crc << 1);
            if (top) crc ^= 0x1021u;
        }
    }
    return crc;
}

static void send_frame(dms_core_t *core, uint8_t type, const uint8_t *payload, uint8_t length) {
    uint8_t frame[DMS_MAX_FRAME] = {MAGIC_0, MAGIC_1, VERSION, type, core->tx_sequence++, length};
    memcpy(frame + 6, payload, length);
    uint16_t crc = dms_crc16(frame + 2, 4u + length);
    frame[6u + length] = (uint8_t)crc;
    frame[7u + length] = (uint8_t)(crc >> 8);
    if (core->tx) core->tx(frame, 8u + length, core->tx_context);
}

void dms_core_init(dms_core_t *core, dms_tx_fn tx, void *context) {
    memset(core, 0, sizeof(*core));
    core->tx = tx;
    core->tx_context = context;
}

static void discard(dms_core_t *core, size_t length) {
    core->used -= length;
    memmove(core->buffer, core->buffer + length, core->used);
}

static void handle_frame(dms_core_t *core, uint32_t now_ms) {
    const uint8_t *p = core->buffer + 6;
    uint8_t type = core->buffer[3], sequence = core->buffer[4], length = core->buffer[5];
    if (type != TYPE_STATUS || length != 4 || p[0] > DMS_SOS || (p[3] & ~FACE_VALID) ||
        (p[0] != DMS_UNKNOWN && !(p[3] & FACE_VALID))) return;
    int32_t dx = (int32_t)((uint16_t)p[1] | ((uint16_t)p[2] << 8));
    if (dx >= 32768) dx -= 65536;
    core->ai_state = (dms_ai_state_t)p[0];
    core->dx = (int16_t)dx;
    core->face_valid = (p[3] & FACE_VALID) != 0;
    core->last_status_ms = now_ms;
    core->has_status = true;
    if (core->ai_state == DMS_SOS && !core->sos_latched) {
        core->sos_latched = true;
        core->alert_muted = false;
    }
    send_frame(core, TYPE_ACK, &sequence, 1);
}

void dms_core_feed(dms_core_t *core, const uint8_t *data, size_t length, uint32_t now_ms) {
    /* A truncated frame must not hold the parser open across a long silence. */
    if (length && core->used && (uint32_t)(now_ms - core->last_byte_ms) >= DMS_FRAME_GAP_MS) {
        core->used = 0;
    }
    if (length) core->last_byte_ms = now_ms;
    for (size_t i = 0; i < length; ++i) {
        if (core->used == sizeof(core->buffer)) discard(core, 1);
        core->buffer[core->used++] = data[i];
        for (;;) {
            if (!core->used) break;
            if (core->buffer[0] != MAGIC_0) { discard(core, 1); continue; }
            if (core->used < 2) break;
            if (core->buffer[1] != MAGIC_1) { discard(core, 1); continue; }
            if (core->used < 6) break;
            if (core->buffer[2] != VERSION || core->buffer[5] > DMS_MAX_PAYLOAD) {
                discard(core, 1); continue;
            }
            size_t total = 8u + core->buffer[5];
            if (core->used < total) break;
            uint16_t received = (uint16_t)core->buffer[total - 2] | ((uint16_t)core->buffer[total - 1] << 8);
            if (dms_crc16(core->buffer + 2, total - 4) != received) { discard(core, 1); continue; }
            handle_frame(core, now_ms);
            discard(core, total);
        }
    }
}

bool dms_core_link_ok(const dms_core_t *core, uint32_t now_ms) {
    return core->has_status && (uint32_t)(now_ms - core->last_status_ms) < DMS_TIMEOUT_MS;
}

bool dms_core_tracking_allowed(const dms_core_t *core, uint32_t now_ms) {
    return dms_core_link_ok(core, now_ms) && core->face_valid && core->ai_state != DMS_UNKNOWN &&
           !core->crash_latched && !core->sos_latched;
}

dms_output_t dms_core_output(const dms_core_t *core, uint32_t now_ms) {
    if (core->crash_latched) return DMS_OUTPUT_CRASH;
    if (core->sos_latched) return DMS_OUTPUT_SOS;
    if (!dms_core_link_ok(core, now_ms)) return DMS_OUTPUT_LINK_LOST;
    if (core->ai_state == DMS_DROWSY) return DMS_OUTPUT_DROWSY;
    if (core->ai_state == DMS_YAWN || core->ai_state == DMS_DISTRACTED) return DMS_OUTPUT_WARNING;
    if (core->ai_state == DMS_UNKNOWN || !core->face_valid) return DMS_OUTPUT_UNKNOWN;
    return DMS_OUTPUT_NORMAL;
}

void dms_core_set_crash(dms_core_t *core, bool active) {
    core->crash_active = active;
    if (active && !core->crash_latched) {
        uint8_t event = 1;
        core->crash_latched = true;
        core->alert_muted = false;
        send_frame(core, TYPE_CRASH, &event, 1);
    }
}

void dms_core_mute(dms_core_t *core) { core->alert_muted = true; }

void dms_core_reset(dms_core_t *core, uint32_t now_ms) {
    if (!core->crash_active) core->crash_latched = false;
    if (dms_core_link_ok(core, now_ms) && core->ai_state != DMS_SOS) core->sos_latched = false;
    core->alert_muted = false;
}
