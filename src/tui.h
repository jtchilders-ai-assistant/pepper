// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2025 The Pepper Collaboration
// Pepper is licensed under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include <cassert>
#include <string>

/// A double-width emoji wrapper for safe printing in two terminal columns.
struct Double_width_emoji {
  Double_width_emoji(std::string_view e) : emoji {e} { assert(e.size() == 1);};
  std::string emoji;
  friend std::ostream& operator<<(std::ostream& o, const Double_width_emoji&);
};

/// Set and get the terminal cursor position.
namespace Terminal_cursor {

struct Position {
  int column;
  int row;
};

Position get();
void set(Position);

}; // namespace Terminal_cursor
