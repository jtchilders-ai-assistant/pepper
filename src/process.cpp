#include "process.h"
#include "utilities.h"
#include <iostream>
#include <sstream>
#include <vector>

Process::Process(const std::string& _proc_str)
{
  auto proc_str = _proc_str;

  // The user can use underscores or whitespace between tokens.
  replace_all(proc_str, "_", " ");

  // Extract tokens from the process string.
  std::istringstream process_iss {proc_str};
  std::vector<std::string> proc_tokens {
      std::istream_iterator<std::string> {process_iss},
      std::istream_iterator<std::string> {}};
  proc_tokens.erase(std::find(proc_tokens.begin(), proc_tokens.end(), "->"));

  // Translate into particle IDs.
  std::transform(proc_tokens.begin(), proc_tokens.end(),
                 std::back_inserter(particles),
                 [](const std::string& s) -> int { return ptcl_atoi(s); });
  n = particles.size();
}

int ptcl_atoi(const std::string& s)
{
  int p;
  switch (s[0]) {
  case 'g':
    p = 0;
    break;
  case 'd':
    p = 1;
    break;
  case 'u':
    p = 2;
    break;
  case 's':
    p = 3;
    break;
  case 'c':
    p = 4;
    break;
  case 'b':
    p = 5;
    break;
  default:
    std::cout << "Error parsing particle '" << s[0] << "'\n";
    abort();
  }
  if (s.size() > 1) {
    switch (s[1]) {
    case '*':
    case 'b':
      p = -p;
      break;
    default:
      std::cout << "Error parsing modifier '" << s[1] << "'\n";
      abort();
    }
  }
  return p;
}
