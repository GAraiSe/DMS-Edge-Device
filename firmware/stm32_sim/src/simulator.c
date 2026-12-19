#include "simulator.h"

dms_telemetry_t dms_sim_sample(uint32_t sequence) {
    bool drowsy = ((sequence - 1u) / 3u) % 2u != 0u;
    dms_telemetry_t sample = {sequence, drowsy ? 5u : 1u, drowsy ? 2u : 0u,
        drowsy ? 180u : 300u, 320u, -1250, 520, 130};
    return sample;
}
