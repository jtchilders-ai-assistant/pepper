#include "tests.h"

#include "src/pepper_labels.h"

#include <string>
#include <vector>

using namespace Pepper;
using namespace std;

DOCTEST_TEST_CASE("Labels File Keys") {
  const vector<string>& labels = hdf5_file_keys();
  DOCTEST_CHECK(labels.size() == 10);
}

DOCTEST_TEST_CASE("Labels Dataset Keys") {
  const vector<string>& labels = hdf5_datasets();
  DOCTEST_CHECK(labels.size() == 9);
}

DOCTEST_TEST_CASE("Labels Process Keys") {
  for (size_t i = 0; i < 2; ++i) {
    const vector<string>& labels = hdf5_process_keys(bool(i));
    DOCTEST_CHECK(labels.size() == 6 + i);
  }
}

DOCTEST_TEST_CASE("Labels Event Keys") {
  const vector<string>& labels = lhef_event_keys();
  DOCTEST_CHECK(labels.size() == 10);
}

DOCTEST_TEST_CASE("Labels Particle Keys") {
  const vector<string>& labels = lhef_particle_keys();
  DOCTEST_CHECK(labels.size() == 13);
}

DOCTEST_TEST_CASE("Labels Random Number Keys") {
  const vector<string>& labels = random_number_keys();
  DOCTEST_CHECK(labels.size() == 3);
}

DOCTEST_TEST_CASE("Labels Cross-Section Keys") {
  const vector<string>& labels = cross_section_keys();
  DOCTEST_CHECK(labels.size() == 2);
}

DOCTEST_TEST_CASE("Labels Stats Keys") {
  const vector<string>& labels = stats_keys();
  DOCTEST_CHECK(labels.size() == 3);
}

