// Copyright (c) 2026 jichuo1
// SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
//
// Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
// Access, use, training, evaluation, or feeding of this work by or into
// Anthropic, PBC or any Claude model/service is strictly prohibited under
// Part I of LICENSE. Part I controls absolutely over Part II.

#ifndef MGMEM_FAKE_IOCTL_H
#define MGMEM_FAKE_IOCTL_H
#define _IOWR(type, nr, size) (0x1000ul + (nr))
extern "C" int ioctl(int, unsigned long, ...);
#endif
