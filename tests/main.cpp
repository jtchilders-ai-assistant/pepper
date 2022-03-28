#define DOCTEST_CONFIG_IMPLEMENT
#define DOCTEST_CONFIG_NO_UNPREFIXED_OPTIONS
#include "doctest.h"

#include "src/cuts.h"
#include "src/event_data.h"
#include "src/math.h"
#include "src/melia_permutations.h"
#include "src/process.h"
#include "src/rambo.h"
#include "src/rng.h"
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

TEST_CASE("gggg event")
{
  const Process proc {"g g -> g g"};
  const int n_ptcl {proc.n_ptcl()};
  int n_currents = (n_ptcl * (n_ptcl - 1)) / 2;
  int n_random_numbers_per_event = 4 * (n_ptcl - 2);
  int n_external_currents = 2 * n_ptcl;
  Event_data evt {n_ptcl,
                  n_currents,
                  n_external_currents,
                  n_random_numbers_per_event,
                  0,
                  0,
                  1};
  Helicity_configurations hel_conf {Helicity_mode::summing, n_ptcl};

  // TODO: Hard-code random numbers instead, because as long as we have no
  // custom rng, we can not be sure that we get te same random numbers on
  // different machines.
  init_random_seed();
  fill_random_numbers(evt);
  
  Massless_rambo rambo {n_ptcl, 14000};
  rambo.fill_momenta(evt);
  CHECK(evt.e(0, 0) == doctest::Approx(-7000));
  CHECK(evt.e(0, 1) == doctest::Approx(-7000));
  CHECK(evt.e(0, 2) == doctest::Approx(6999.9999999999627));
  CHECK(evt.e(0, 3) == doctest::Approx(6999.9999999999809));
  CHECK(evt.px(0, 0) == doctest::Approx(0));
  CHECK(evt.px(0, 1) == doctest::Approx(0));
  CHECK(evt.px(0, 2) == doctest::Approx(5889.1628963490375));
  CHECK(evt.px(0, 3) == doctest::Approx(-5889.1628963490011));
  CHECK(evt.py(0, 0) == doctest::Approx(0));
  CHECK(evt.py(0, 1) == doctest::Approx(0));
  CHECK(evt.py(0, 2) == doctest::Approx(1312.2138663035253));
  CHECK(evt.py(0, 3) == doctest::Approx(-1312.2138663035221));
  CHECK(evt.pz(0, 0) == doctest::Approx(-7000));
  CHECK(evt.pz(0, 1) == doctest::Approx(7000));
  CHECK(evt.pz(0, 2) == doctest::Approx(3549.0639821432928));
  CHECK(evt.pz(0, 3) == doctest::Approx(-3549.063982143311));

  Cuts cuts {n_ptcl, 20.0, 2.5, 0.4};
  int n_passed = cuts.apply(evt);
  CHECK(n_passed == 1);

  hel_conf.precalculate_all_external_states(evt, proc);
  // Polarisation vectors for gluon 0
  CHECK(evt.external_c0(0, 0, Helicity::plus).real() == doctest::Approx(-0.49999999999999994));
  CHECK(evt.external_c0(0, 0, Helicity::plus).imag() == doctest::Approx(0.49999999999999994));
  CHECK(evt.external_c1(0, 0, Helicity::plus).real() == doctest::Approx(-0.70710678118654746));
  CHECK(evt.external_c1(0, 0, Helicity::plus).imag() == doctest::Approx(0));
  CHECK(evt.external_c2(0, 0, Helicity::plus).real() == doctest::Approx(0));
  CHECK(evt.external_c2(0, 0, Helicity::plus).imag() == doctest::Approx(0.70710678118654746));
  CHECK(evt.external_c3(0, 0, Helicity::plus).real() == doctest::Approx(-0.49999999999999994));
  CHECK(evt.external_c3(0, 0, Helicity::plus).imag() == doctest::Approx(0.49999999999999994));
  CHECK(evt.external_c0(0, 0, Helicity::minus).real() == doctest::Approx(-0.49999999999999994));
  CHECK(evt.external_c0(0, 0, Helicity::minus).imag() == doctest::Approx(-0.49999999999999994));
  CHECK(evt.external_c1(0, 0, Helicity::minus).real() == doctest::Approx(-0.70710678118654746));
  CHECK(evt.external_c1(0, 0, Helicity::minus).imag() == doctest::Approx(0));
  CHECK(evt.external_c2(0, 0, Helicity::minus).real() == doctest::Approx(0));
  CHECK(evt.external_c2(0, 0, Helicity::minus).imag() == doctest::Approx(-0.70710678118654746));
  CHECK(evt.external_c3(0, 0, Helicity::minus).real() == doctest::Approx(-0.49999999999999994));
  CHECK(evt.external_c3(0, 0, Helicity::minus).imag() == doctest::Approx(-0.49999999999999994));
  // Polarisation vectors for gluon 1
  CHECK(evt.external_c0(0, 1, Helicity::plus).real() == doctest::Approx(0.5));
  CHECK(evt.external_c0(0, 1, Helicity::plus).imag() == doctest::Approx(0.5));
  CHECK(evt.external_c1(0, 1, Helicity::plus).real() == doctest::Approx(0.70710678118654746));
  CHECK(evt.external_c1(0, 1, Helicity::plus).imag() == doctest::Approx(-8.6595605623549316e-17));
  CHECK(evt.external_c2(0, 1, Helicity::plus).real() == doctest::Approx(8.6595605623549316e-17));
  CHECK(evt.external_c2(0, 1, Helicity::plus).imag() == doctest::Approx(0.70710678118654746));
  CHECK(evt.external_c3(0, 1, Helicity::plus).real() == doctest::Approx(-0.5));
  CHECK(evt.external_c3(0, 1, Helicity::plus).imag() == doctest::Approx(-0.5));
  CHECK(evt.external_c0(0, 1, Helicity::minus).real() == doctest::Approx(0.5));
  CHECK(evt.external_c0(0, 1, Helicity::minus).imag() == doctest::Approx(-0.5));
  CHECK(evt.external_c1(0, 1, Helicity::minus).real() == doctest::Approx(0.70710678118654746));
  CHECK(evt.external_c1(0, 1, Helicity::minus).imag() == doctest::Approx(-8.6595605623549316e-17));
  CHECK(evt.external_c2(0, 1, Helicity::minus).real() == doctest::Approx(-8.6595605623549316e-17));
  CHECK(evt.external_c2(0, 1, Helicity::minus).imag() == doctest::Approx(-0.70710678118654746));
  CHECK(evt.external_c3(0, 1, Helicity::minus).real() == doctest::Approx(-0.5));
  CHECK(evt.external_c3(0, 1, Helicity::minus).imag() == doctest::Approx(0.5));
  // Polarisation vectors for gluon 2
  CHECK(evt.external_c0(0, 2, Helicity::plus).real() == doctest::Approx(-0.78091005029771887));
  CHECK(evt.external_c0(0, 2, Helicity::plus).imag() == doctest::Approx(1.5997550805232579));
  CHECK(evt.external_c1(0, 2, Helicity::plus).real() == doctest::Approx(-1.0319847861739633));
  CHECK(evt.external_c1(0, 2, Helicity::plus).imag() == doctest::Approx(1.2718884075400851));
  CHECK(evt.external_c2(0, 2, Helicity::plus).real() == doctest::Approx(-0.072388797950526593));
  CHECK(evt.external_c2(0, 2, Helicity::plus).imag() == doctest::Approx(0.99050692381116945));
  CHECK(evt.external_c3(0, 2, Helicity::plus).real() == doctest::Approx(0.19896675524504848));
  CHECK(evt.external_c3(0, 2, Helicity::plus).imag() == doctest::Approx(0.67853683047219837));
  CHECK(evt.external_c0(0, 2, Helicity::minus).real() == doctest::Approx(-0.78091005029771887));
  CHECK(evt.external_c0(0, 2, Helicity::minus).imag() == doctest::Approx(-1.5997550805232579));
  CHECK(evt.external_c1(0, 2, Helicity::minus).real() == doctest::Approx(-1.0319847861739633));
  CHECK(evt.external_c1(0, 2, Helicity::minus).imag() == doctest::Approx(-1.2718884075400851));
  CHECK(evt.external_c2(0, 2, Helicity::minus).real() == doctest::Approx(-0.072388797950526593));
  CHECK(evt.external_c2(0, 2, Helicity::minus).imag() == doctest::Approx(-0.99050692381116945));
  CHECK(evt.external_c3(0, 2, Helicity::minus).real() == doctest::Approx(0.19896675524504848));
  CHECK(evt.external_c3(0, 2, Helicity::minus).imag() == doctest::Approx(-0.67853683047219837));
  // Polarisation vectors for gluon 3
  CHECK(evt.external_c0(0, 3, Helicity::plus).real() == doctest::Approx(0.21871404835925767));
  CHECK(evt.external_c0(0, 3, Helicity::plus).imag() == doctest::Approx(0.1762171610893431));
  CHECK(evt.external_c1(0, 3, Helicity::plus).real() == doctest::Approx(0.12410016900951064));
  CHECK(evt.external_c1(0, 3, Helicity::plus).imag() == doctest::Approx(-0.3744612292902067));
  CHECK(evt.external_c2(0, 3, Helicity::plus).real() == doctest::Approx(0.18520820446167652));
  CHECK(evt.external_c2(0, 3, Helicity::plus).imag() == doctest::Approx(0.62366992842564017));
  CHECK(evt.external_c3(0, 3, Helicity::plus).real() == doctest::Approx(-0.70578531013445467));
  CHECK(evt.external_c3(0, 3, Helicity::plus).imag() == doctest::Approx(0.043209906253214421));
  CHECK(evt.external_c0(0, 3, Helicity::minus).real() == doctest::Approx(0.21871404835925767));
  CHECK(evt.external_c0(0, 3, Helicity::minus).imag() == doctest::Approx(-0.1762171610893431));
  CHECK(evt.external_c1(0, 3, Helicity::minus).real() == doctest::Approx(0.12410016900951064));
  CHECK(evt.external_c1(0, 3, Helicity::minus).imag() == doctest::Approx(0.3744612292902067));
  CHECK(evt.external_c2(0, 3, Helicity::minus).real() == doctest::Approx(0.18520820446167652));
  CHECK(evt.external_c2(0, 3, Helicity::minus).imag() == doctest::Approx(-0.62366992842564017));
  CHECK(evt.external_c3(0, 3, Helicity::minus).real() == doctest::Approx(-0.70578531013445467));
  CHECK(evt.external_c3(0, 3, Helicity::minus).imag() == doctest::Approx(-0.043209906253214421));
}
