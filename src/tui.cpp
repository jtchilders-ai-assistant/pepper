// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2025 The Pepper Collaboration
// Pepper is licensed under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "tui.h"

#include <iostream>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

Terminal_cursor::Position Terminal_cursor::get()
{
  // Set terminal in raw mode.
  struct termios old_tio, new_tio;
  tcgetattr(STDIN_FILENO, &old_tio);
  new_tio = old_tio;
  new_tio.c_lflag &= ~(ICANON | ECHO);
  tcsetattr(STDIN_FILENO, TCSANOW, &new_tio);

  // Send Cursor Position Query.
  std::cout << "\033[6n" << std::flush;

  // Read response.
  char buffer[32];
  size_t i = 0;
  char ch;
  while (i < sizeof(buffer) - 1 && read(STDIN_FILENO, &ch, 1) == 1) {
    buffer[i++] = ch;
    if (ch == 'R')
      break;
  }
  buffer[i] = '\0';

  // Reset terminal.
  tcsetattr(STDIN_FILENO, TCSANOW, &old_tio);

  // Parse response (Format: \033[row;colR)
  int row, col;
  if (sscanf(buffer, "\033[%d;%dR", &row, &col) == 2) {
    return {col - 1, row - 1}; // convert to 0-based
  }
  return {-1, -1}; // error
}

void Terminal_cursor::set(Terminal_cursor::Position pos)
{
  std::cout << "\033[" << (pos.row + 1) << ";" << (pos.column + 1) << "H"
            << std::flush;
}

std::ostream& operator<<(std::ostream& o, const Double_width_emoji& e)
{
  Terminal_cursor::Position before = Terminal_cursor::get();
  o << e.emoji << std::flush;
  auto after = Terminal_cursor::get();
  if (before.column == -1 || after.column == -1)
    return o << ' ';
  auto width = after.column - before.column;
  if (width == 1)
    return o << ' ';
  return o;
}
