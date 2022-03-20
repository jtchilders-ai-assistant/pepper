#define DOCTEST_CONFIG_IMPLEMENT
#define DOCTEST_CONFIG_NO_UNPREFIXED_OPTIONS
#include "doctest.h"

#include "src/math.h"
#include "src/melia_permutations.h"
#include "src/process.h"
#include "src/settings.h"

Settings settings;

// Cf.
// https://github.com/doctest/doctest/blob/master/doc/markdown/commandline.md
class dt_removed {
  std::vector<char*> vec;

public:
  dt_removed(char** argv_in)
  {
    for (; *argv_in; ++argv_in)
      if (strncmp(*argv_in, "--dt-", strlen("--dt-")) != 0)
        vec.push_back(*argv_in);
    vec.push_back(NULL);
  }
  int argc() { return static_cast<int>(vec.size()) - 1; }
  char** argv() { return &vec[0]; }
};

int main(int argc, char** argv)
{
  doctest::Context context(argc, argv);
  dt_removed args(argv);
  settings.read(args.argc(), args.argv());
  return context.run();
}

TEST_CASE("Factorials")
{
  CHECK(factorial(1) == 1);
  CHECK(factorial(2) == 2);
  CHECK(factorial(3) == 6);
  CHECK(factorial(10) == 3628800);
}

void check_permutation(const std::string& proc_str, const std::vector<int>& expected)
{
  const Process proc {proc_str};
  const Melia_permutations perm {proc};
  CHECK(perm.get() == expected);
}

TEST_CASE("Melia permutations")
{
  check_permutation("d u -> d u",
                    {2, 0, 3, 1});
  check_permutation("d d -> d d",
                    {2, 0, 3, 1,
                     2, 1, 3, 0});
  check_permutation("d u -> g d u s sb",
                    {3, 0, 2, 4, 1, 5, 6,
                     3, 0, 2, 5, 6, 4, 1,
                     3, 0, 4, 2, 1, 5, 6,
                     3, 0, 5, 2, 6, 4, 1,
                     3, 0, 4, 1, 2, 5, 6,
                     3, 0, 5, 6, 2, 4, 1,
                     3, 0, 4, 1, 5, 2, 6,
                     3, 0, 5, 6, 4, 2, 1,
                     3, 0, 4, 1, 5, 6, 2,
                     3, 0, 5, 6, 4, 1, 2,
                     3, 0, 2, 4, 5, 6, 1,
                     3, 0, 2, 5, 4, 1, 6,
                     3, 0, 4, 2, 5, 6, 1,
                     3, 0, 5, 2, 4, 1, 6,
                     3, 0, 4, 5, 2, 6, 1,
                     3, 0, 5, 4, 2, 1, 6,
                     3, 0, 4, 5, 6, 2, 1,
                     3, 0, 5, 4, 1, 2, 6,
                     3, 0, 4, 5, 6, 1, 2,
                     3, 0, 5, 4, 1, 6, 2});
  check_permutation("g g -> g g g",
                    {0, 1, 2, 3, 4,
                     0, 1, 3, 2, 4,
                     0, 2, 1, 3, 4,
                     0, 3, 1, 2, 4,
                     0, 2, 3, 1, 4,
                     0, 3, 2, 1, 4});
}
