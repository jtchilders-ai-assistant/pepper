#ifndef PROCESS_H
#define PROCESS_H

#include <string>
#include <vector>

class Process {

public:
  Process(const std::string& proc_str);
  int n_ptcl() const { return n; };

private:
  int n {0};
  std::vector<int> particles;
};

int ptcl_atoi(const std::string& s);

#endif
