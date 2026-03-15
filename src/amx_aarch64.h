#pragma once

#include <stdint.h>

#define APPLE_DSP_AMX_NOP_OP_IMM5(op, imm5) \
    __asm__("nop\n" "nop\n" "nop\n" ".word (0x201000 + (%0 << 5) + %1)" : : "i"(op), "i"(imm5) : "memory")

#define APPLE_DSP_AMX_OP_GPR(op, gpr) \
    __asm__(".word (0x201000 + (%0 << 5) + 0%1 - ((0%1 >> 4) * 6))" : : "i"(op), "r"((uint64_t)(gpr)) : "memory")

#define APPLE_DSP_AMX_LDX(gpr) APPLE_DSP_AMX_OP_GPR(0, gpr)
#define APPLE_DSP_AMX_LDY(gpr) APPLE_DSP_AMX_OP_GPR(1, gpr)
#define APPLE_DSP_AMX_LDZ(gpr) APPLE_DSP_AMX_OP_GPR(4, gpr)
#define APPLE_DSP_AMX_STZ(gpr) APPLE_DSP_AMX_OP_GPR(5, gpr)
#define APPLE_DSP_AMX_VECFP(gpr) APPLE_DSP_AMX_OP_GPR(19, gpr)
#define APPLE_DSP_AMX_SET() APPLE_DSP_AMX_NOP_OP_IMM5(17, 0)
#define APPLE_DSP_AMX_CLR() APPLE_DSP_AMX_NOP_OP_IMM5(17, 1)

#define APPLE_DSP_AMX_MATFP(gpr) APPLE_DSP_AMX_OP_GPR(21, gpr)
