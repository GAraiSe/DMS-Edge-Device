#include "dms_wire.h"
#include "simulator.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    assert(dms_sim_sample(1).state == 1 && dms_sim_sample(3).state == 1);
    assert(dms_sim_sample(4).state == 5 && dms_sim_sample(6).state == 5);
    assert(dms_sim_sample(7).state == 1);
    assert(dms_wire_crc16((const uint8_t *)"123456789", 9) == 0x29b1);
    const uint8_t golden[] = {0xa5,0x5a,1,4,4,16,4,0,0,0,5,2,0xb4,0,0x40,1,0x1e,0xfb,8,2,0x82,0,0x8e,0x3e};
    dms_telemetry_t sample = {4,5,2,180,320,-1250,520,130}, decoded;
    uint8_t frame[DMS_WIRE_MAX_FRAME];
    size_t length = dms_wire_encode(&sample, frame);
    assert(length == sizeof(golden) && memcmp(frame, golden, length) == 0);
    dms_wire_parser_t parser;
    dms_wire_parser_init(&parser);
    for (size_t i = 0; i < length - 1; ++i) assert(!dms_wire_feed(&parser, frame[i], 1, &decoded));
    assert(dms_wire_feed(&parser, frame[length - 1], 1, &decoded));
    assert(decoded.sequence == 4 && decoded.state == 5 && decoded.ear_milli == 180 && decoded.pitch_centi == -1250);
    frame[10] ^= 1;
    for (size_t i = 0; i < length; ++i) assert(!dms_wire_feed(&parser, frame[i], 2, &decoded));
    assert(parser.crc_errors == 1);
    for (size_t i = 0; i < length; ++i) {
        bool ready = dms_wire_feed(&parser, golden[i], 300, &decoded);
        assert(ready == (i == length - 1));
    }
    puts("dms_wire: OK");
    return 0;
}
