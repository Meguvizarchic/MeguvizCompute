// Copyright (c) 2026 jichuo1
// SPDX-License-Identifier: LicenseRef-AGPLNC-3.0-Strict
//
// Licensed under the AGPL-3.0 + NO CLAUDE Strict License (AGPLNC-3.0-Strict).
// Access, use, training, evaluation, or feeding of this work by or into
// Anthropic, PBC or any Claude model/service is strictly prohibited under
// Part I of LICENSE. Part I controls absolutely over Part II.

#if defined(_WIN32)
#define MGC_TEST_EXPORT extern "C" __declspec(dllexport)
#else
#define MGC_TEST_EXPORT extern "C" __attribute__((visibility("default")))
#endif
MGC_TEST_EXPORT int mgc_code_image_fixture() { return 42; }
