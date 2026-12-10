#pragma once
#include "fastllm.h"

namespace fastllm {
size_t HostExpertPinBudget(const char *luid, unsigned nodeMask, size_t &pageSize);
bool HostExpertPinHeadroom();
}
