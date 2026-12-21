#include "cuda_shim.h"
#include "batched_shim.h"
#include "../../mcl/kernels.cu"
#include "../../mcl/kernels_batched.cu"
#include "batched_driver.h"

extern "C" {

int mclb_emu_line_words(void) { return MCL_W; }

void mclb_emu_fill_api(mclb_api* a) { emu_fill_api(a); }

uint64_t mclb_emu_kernel(const char* name) { return (uint64_t)(uintptr_t)emu_kernel(name); }

int mclb_emu_launch(uint64_t handle, unsigned gx, unsigned bx, const uint64_t* args, int nargs) {
    EmuKernel* k = (EmuKernel*)(uintptr_t)handle;
    if (!k || nargs > 16) return 1;
    void* params[16];
    for (int i = 0; i < nargs; i++) params[i] = (void*)&args[i];
    emu_launches++;
    k->run(gx, bx, params);
    return 0;
}

void mclb_emu_set_corrupt(long long at) {
    emu_corrupt_at = at;
    emu_copied = 0;
}

void mclb_emu_set_corrupt_nth(unsigned long long nth, unsigned long long min_bytes) {
    emu_corrupt_nth = nth;
    emu_corrupt_min = min_bytes;
    emu_big_calls = 0;
}

void mclb_emu_set_drop(unsigned long long nth, int all, unsigned long long min_bytes, int short_copy, int dir) {
    emu_drop_nth = nth;
    emu_drop_all = all;
    emu_drop_min = min_bytes;
    emu_drop_short = short_copy;
    emu_drop_dir = dir;
    emu_drop_calls = 0;
    emu_dropped_calls = 0;
}
unsigned long long mclb_emu_dropped(void) { return emu_dropped_calls; }

void mclb_emu_set_place_fault(unsigned long long nth) {
    emu_place_fault_nth = nth;
    emu_place_calls = 0;
}

unsigned long long mclb_emu_launches(void) { return emu_launches; }
unsigned long long mclb_emu_htod_calls(void) { return emu_htod_calls; }

void mclb_emu_set_pending(int on, unsigned long long fail_htod_nth, unsigned long long fail_launch_nth, int sticky,
                          int never_idle) {
    emu_set_pending(on, fail_htod_nth, fail_launch_nth, sticky, never_idle);
}
void mclb_emu_set_fail_stream_create(int on) { emu_fail_stream_create = on; }
void mclb_emu_set_fail_query_nth(unsigned long long nth) {
    emu_fail_query_nth = nth;
    emu_query_seen = 0;
}
unsigned long long mclb_emu_pending_in(uint64_t base, uint64_t len) { return emu_pending_in(base, len, 0); }
unsigned long long mclb_emu_pending_total(void) { return emu_pending_total(); }
unsigned long long mclb_emu_violations(void) { return emu_violations; }
int mclb_emu_failed(void) { return emu_failed; }
}
