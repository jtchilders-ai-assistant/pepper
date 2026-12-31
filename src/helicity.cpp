// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "helicity.h"
#include <iostream>

std::ostream& operator<<(std::ostream& os, Helicity h)
{
  switch (h) {
    case Helicity::unset:
      return os << "unset";
    case Helicity::plus:
      return os << "+";
    case Helicity::minus:
      return os << "-";
  }
  return os;
}

