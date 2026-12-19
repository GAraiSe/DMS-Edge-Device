#ifndef DMS_WIRE_H
#define DMS_WIRE_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define DMS_WIRE_MAGIC0 0xa5u
#define DMS_WIRE_MAGIC1 0x5au
#define DMS_WIRE_VERSION 1u
#define DMS_WIRE_TELEMETRY 4u
#define DMS_WIRE_PAYLOAD 16u
#define DMS_WIRE_MAX_PAYLOAD 32u
#define DMS_WIRE_MAX_FRAME 40u

/* EAR/MAR are thousandths, angles are signed hundredths of a degree. */
typedef struct {
    uint32_t sequence;
    uint8_t state;
    uint8_t level;
    uint16_t ear_milli;
    uint16_t mar_milli;
    int16_t pitch_centi;
    int16_t yaw_centi;
    int16_t roll_centi;
} dms_telemetry_t;

typedef struct {
    uint8_t buffer[DMS_WIRE_MAX_FRAME];
    size_t used;
    uint32_t last_byte_ms;
    uint32_t crc_errors;
    uint32_t invalid_frames;
    uint32_t partial_timeouts;
} dms_wire_parser_t;

uint16_t dms_wire_crc16(const uint8_t *data, size_t len);
size_t dms_wire_encode(const dms_telemetry_t *value, uint8_t out[DMS_WIRE_MAX_FRAME]);
void dms_wire_parser_init(dms_wire_parser_t *parser);
/* Returns true only when a complete, validated telemetry frame was decoded. */
bool dms_wire_feed(dms_wire_parser_t *parser, uint8_t byte, uint32_t now_ms, dms_telemetry_t *out);
#ifdef __cplusplus
}
#endif
#endif
