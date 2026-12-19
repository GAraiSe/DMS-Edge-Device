/* DEPRECATED PROTOCOL (DMS-04): Bản HAL cũ (type=1, 4-byte payload) KHÔNG tương thích với
 * src/dms/stm32_bridge.py. Chuẩn giao thức duy nhất đang dùng là Wire v1 (type=0x10/0x11, 19B)
 * tại firmware/stm32_arduino/DMS_Node/DMS_Node.ino. */
#ifndef DMS_CORE_H
#define DMS_CORE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define DMS_TIMEOUT_MS 1500u
#define DMS_FRAME_GAP_MS 250u
#define DMS_MAX_PAYLOAD 32u
#define DMS_MAX_FRAME (8u + DMS_MAX_PAYLOAD)

typedef enum {
    DMS_UNKNOWN = 0, DMS_NORMAL, DMS_BLINKING, DMS_YAWN,
    DMS_DISTRACTED, DMS_DROWSY, DMS_SOS
} dms_ai_state_t;

typedef enum {
    DMS_OUTPUT_LINK_LOST = 0, DMS_OUTPUT_UNKNOWN, DMS_OUTPUT_NORMAL,
    DMS_OUTPUT_WARNING, DMS_OUTPUT_DROWSY, DMS_OUTPUT_SOS, DMS_OUTPUT_CRASH
} dms_output_t;

/* The callback must copy/queue data before returning; do not block in an ISR. */
typedef void (*dms_tx_fn)(const uint8_t *data, size_t length, void *context);

typedef struct {
    uint8_t buffer[DMS_MAX_FRAME];
    size_t used;
    uint32_t last_byte_ms;
    uint32_t last_status_ms;
    bool has_status;
    bool face_valid;
    bool crash_active;
    bool crash_latched;
    bool sos_latched;
    bool alert_muted;
    int16_t dx;
    dms_ai_state_t ai_state;
    uint8_t tx_sequence;
    dms_tx_fn tx;
    void *tx_context;
} dms_core_t;

void dms_core_init(dms_core_t *core, dms_tx_fn tx, void *context);
uint16_t dms_crc16(const uint8_t *data, size_t length);
/* Feed bytes from a foreground task after DMA/ring-buffer reception. */
void dms_core_feed(dms_core_t *core, const uint8_t *data, size_t length, uint32_t now_ms);
bool dms_core_link_ok(const dms_core_t *core, uint32_t now_ms);
bool dms_core_tracking_allowed(const dms_core_t *core, uint32_t now_ms);
dms_output_t dms_core_output(const dms_core_t *core, uint32_t now_ms);
void dms_core_set_crash(dms_core_t *core, bool active);
void dms_core_mute(dms_core_t *core);
/* Reset latches only after the corresponding input is no longer active. */
void dms_core_reset(dms_core_t *core, uint32_t now_ms);

#endif
