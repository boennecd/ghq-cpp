#include <quadLik/likelihood.h>
#include <testthat.h>
#include <limits>
#include <vector>

context("Log-likelihood contributions") {
  using namespace quadLik;

  test_that("the parameter count distinguishes two seven-entry layouts") {
    std::vector<double> const raw{2, 4, -2, 6, 8, 8, 10};
    auto values = raw;
    log_likelihood(values.data(), values.size(), 2);
    std::vector<double> const expected{std::log(2.), 2, -1, -1, 6, 6, 4};
    expect_true(values == expected);
    values = raw;
    log_likelihood(values.data(), values.size(), 6);
    for(size_t i = 1; i < values.size(); ++i)
      expect_true(values[i] == raw[i] / 2);
  }
  test_that("the accumulated score and Hessian differentiate the sum of logs") {
    for(size_t p : {1, 2, 3}){
      std::vector<double> beta{.25, -.5, .75};
      beta.resize(p);
      auto likelihood = [](std::vector<double> const &b, double offset){
        for(double x : b)
          offset += x*x;
        return offset;
      };
      auto objective = [&](std::vector<double> const &b){
        return std::log(likelihood(b, 1)) + std::log(likelihood(b, 2));
      };
      std::vector<double> total(1 + p + p*p);
      for(double offset : {1., 2.}){
        std::vector<double> raw(total.size());
        raw[0] = likelihood(beta, offset);
        for(size_t i = 0; i < p; ++i){
          raw[1 + i] = 2 * beta[i];
          raw[1 + p + i + i*p] = 2;
        }
        auto const original = raw;
        add_log_likelihood(total.data(), raw.data(), raw.size(), p);
        expect_true(raw == original);
      }
      expect_true(total[0] == objective(beta));
      // Central second differences balance rounding and truncation near eps^(1/4).
      double const h = 1e-4;
      for(size_t i = 0; i < p; ++i){
        auto plus = beta, minus = beta;
        plus[i] += h;
        minus[i] -= h;
        double const g = (objective(plus) - objective(minus)) / (2*h);
        expect_true(std::abs(total[1 + i] - g) < 1e-7);
        for(size_t j = 0; j < p; ++j){
          auto difference = [&](double delta){
            auto a = plus, b = minus;
            a[j] += delta;
            b[j] += delta;
            return objective(a) - objective(b);
          };
          double const H = (difference(h) - difference(-h)) / (4*h*h);
          expect_true(std::abs(total[1 + p + i + j*p] - H) < 1e-7);
        }
      }
    }
  }

  test_that("small likelihoods and shorter layouts work without squaring L") {
    double raw[]{1e-200, 2e-200, 3e-200};
    double total[]{1, 2, 3};
    add_log_likelihood(total, raw, 1, 1);
    expect_true(total[0] == 1 + std::log(raw[0]));
    expect_true(total[1] == 2);
    add_log_likelihood(total, raw, 2, 1);
    expect_true(total[1] == 4);
    expect_true(total[2] == 3);
    log_likelihood(raw, 3, 1);
    expect_true(std::abs(raw[2] + 1) < 1e-14);
  }

  test_that("large Hessian terms cancel before overflow") {
    double raw[]{0x1p-600, 1., 0x1p600};
    double total[]{0, 0, 3};
    add_log_likelihood(total, raw, 3, 1);
    expect_true(total[2] == 3);
    log_likelihood(raw, 3, 1);
    expect_true(raw[1] == 0x1p600);
    expect_true(raw[2] == 0);
  }

  test_that("bad inputs fail before changing the result") {
    double z[]{1, 2, 3};
    double total[]{4, 5, 6};
    for(double x : {0., -1., std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::quiet_NaN()}){
      double value = x;
      CATCH_REQUIRE_THROWS_AS(log_likelihood(&value, 1, 1), std::domain_error);
    }
    CATCH_REQUIRE_THROWS_AS(log_likelihood(nullptr, 1, 1), std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(log_likelihood(z, 0, 1), std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(log_likelihood(z, 1, 0), std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(log_likelihood(z, 2, 2), std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(log_likelihood(z, 3, std::numeric_limits<size_t>::max()), std::invalid_argument);
    CATCH_REQUIRE_THROWS_AS(add_log_likelihood(z, z, 3, 1), std::invalid_argument);
    double partial[6]{1};
    CATCH_REQUIRE_THROWS_AS(log_likelihood(partial, 6, 2), std::invalid_argument);
    z[2] = std::numeric_limits<double>::infinity();
    CATCH_REQUIRE_THROWS_AS(add_log_likelihood(total, z, 3, 1), std::domain_error);
    expect_true(total[0] == 4);
    expect_true(total[1] == 5);
    expect_true(total[2] == 6);
  }
}
