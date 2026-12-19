#include "dms_core.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static uint8_t sent[DMS_MAX_FRAME];
static size_t sent_length;
static void capture(const uint8_t *data, size_t length, void *context) {
    (void)context;
    memcpy(sent, data, length);
    sent_length = length;
}

static void status(dms_core_t *c, uint8_t state, uint8_t flags, uint32_t t) {
    uint8_t f[] = {0xa5, 0x5a, 1, 1, 7, 4, state, 0x85, 0xff, flags, 0, 0};
    uint16_t crc = dms_crc16(f + 2, 8);
    f[10] = (uint8_t)crc; f[11] = (uint8_t)(crc >> 8);
    dms_core_feed(c, f, sizeof(f), t);
}

int main(void) {
    dms_core_t core;
    dms_core_init(&core, capture, NULL);
    assert(dms_crc16((const uint8_t *)"123456789", 9) == 0x29b1);
    assert(dms_core_output(&core, 0) == DMS_OUTPUT_LINK_LOST);
    const uint8_t golden[] = {0xa5, 0x5a, 1, 1, 42, 4, 5, 0x85, 0xff, 1, 0xb1, 0x8b};
    dms_core_feed(&core, golden, 5, 100);
    assert(!core.has_status);
    dms_core_feed(&core, golden + 5, sizeof(golden) - 5, 100);
    assert(core.ai_state == DMS_DROWSY && core.dx == -123);
    assert(dms_core_output(&core, 100) == DMS_OUTPUT_DROWSY);
    assert(dms_core_tracking_allowed(&core, 100));
    assert(sent_length == 9 && sent[3] == 2 && sent[6] == 42);
    assert(dms_core_link_ok(&core, 1599));
    assert(!dms_core_link_ok(&core, 1600));
    assert(!dms_core_tracking_allowed(&core, 1600));

    /* A corrupted length must not indefinitely hide a following good frame. */
    const uint8_t partial[] = {0xa5, 0x5a, 1, 1, 0, 32};
    dms_core_feed(&core, partial, sizeof(partial), 1610);
    dms_core_feed(&core, golden, sizeof(golden), 1860);
    assert(dms_core_link_ok(&core, 1860));
    assert(core.ai_state == DMS_DROWSY);

    dms_core_init(&core, capture, NULL);

    uint8_t bad[sizeof(golden)];
    memcpy(bad, golden, sizeof(bad)); bad[10] ^= 1;
    dms_core_feed(&core, bad, sizeof(bad), 1700);
    assert(!dms_core_link_ok(&core, 1700));
    status(&core, DMS_NORMAL, 0, 1800); /* impossible status rejected */
    assert(!dms_core_link_ok(&core, 1800));
    status(&core, DMS_SOS, 1, 1900);
    assert(dms_core_output(&core, 1900) == DMS_OUTPUT_SOS);
    dms_core_reset(&core, 1900);
    assert(core.sos_latched);
    status(&core, DMS_NORMAL, 1, 2000);
    dms_core_reset(&core, 2000);
    assert(!core.sos_latched);

    dms_core_set_crash(&core, true);
    assert(dms_core_output(&core, 2000) == DMS_OUTPUT_CRASH);
    assert(sent[3] == 3 && sent[6] == 1);
    dms_core_reset(&core, 2000);
    assert(core.crash_latched);
    dms_core_set_crash(&core, false);
    dms_core_reset(&core, 2000);
    assert(dms_core_output(&core, 2000) == DMS_OUTPUT_NORMAL);

    status(&core, DMS_NORMAL, 1, UINT32_MAX - 500);
    assert(dms_core_link_ok(&core, 500)); /* uint32 tick wraps */
    assert(!dms_core_link_ok(&core, 1000));
    puts("dms_core: OK");
    return 0;
}
