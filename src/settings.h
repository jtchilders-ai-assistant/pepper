#ifndef SETTINGS_H
#define SETTINGS_H

#include <string>

// user options (set to their default values)
struct Settings {
  void read(int argc, char** argv);
  std::string process {"d u -> d u"};
  std::string data_path {"."};
  int batch_size {1};
  int n_batches {1};

private:
  int print_short_help_and_exit(int argc, char** argv);
};

#endif
