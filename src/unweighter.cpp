// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers <taylor@jtchilders.com>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "unweighter.h"
#include "event_handle.h"
#include "unweight_kernel.h"

void Unweighter::unweight(Event_handle& evt) const
{
  if (w_max <= 0.0)
    return;
  const auto& _w_max = w_max;
  RUN_KERNEL(unweight_kernel, evt, _w_max);
}
