#ifndef PEPPER_TIMING_H
#define PEPPER_TIMING_H

#include <chrono>
#include <map>
#include <string>
#include <iostream>

#define PEPPER_TIMING_ENABLED 1

#if PEPPER_TIMING_ENABLED

namespace Timing {
void initialise();
void finalise(double duration);
void register_duration(const std::vector<std::string>& labels, double duration);
void print_durations(std::ostream&);
}; // namespace Timing

class Timer {
private:
  // Type aliases to make accessing nested type easier
  using Clock = std::chrono::steady_clock;
  using Second = std::chrono::duration<double, std::ratio<1>>;

  std::chrono::time_point<Clock> m_beg {Clock::now()};

public:
  void reset() { m_beg = Clock::now(); }

  double elapsed() const
  {
    return std::chrono::duration_cast<Second>(Clock::now() - m_beg).count();
  }

  void register_elapsed(const std::vector<std::string>& duration_labels) const
  {
    Timing::register_duration(duration_labels, elapsed());
  }
};

#else

// add dummy implementation if timing is disabled

namespace Timing {
inline void initialise() { };
inline void finalise(double) { };
inline void register_duration(const std::vector<std::string>&, double) { };
inline void print_durations(std::ostream&) { };
}; // namespace Timing

class Timer {
public:
  void reset() { }
  double elapsed() const { return 0.0; }
  void register_elapsed(const std::vector<std::string>&) const { }
};

#endif

#endif
