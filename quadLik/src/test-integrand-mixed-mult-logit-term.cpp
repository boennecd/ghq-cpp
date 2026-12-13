#include <RcppArmadillo.h>
#include <quadLik/gaussian/hermite.h>
#include <quadLik/gaussian/derivative-check.h>
#include <quadLik/integrand-mixed-mult-logit-term.h>
#include <testthat.h>

using namespace quadLik;

namespace {
constexpr size_t n_vars{3};
arma::mat const eta
  {
    ([]{
      arma::mat out{-0.231792563572526, 0.539682839997113, -0.00460151582956314, 0.435237016528845, 0.983812189660966, -0.239929641131312, 0.554890442639589, 0.869410462211818, -0.575714957434684, 0.303347532171756, -0.748889808077365, -0.465558662544936};
      out.reshape(n_vars, 4);
      return out;
    })()
  };
arma::mat const Sigma
  {
    ([]{
      arma::mat out{1.07173376588632, 0.760530258851724, -0.920427236518008, 0.760530258851724, 3.4214999078618, -1.56325086522103, -0.920427236518008, -1.56325086522103, 2.44510218991128};
      out.reshape(n_vars, n_vars);
      return out;
    })()
  };
arma::uvec const which_cat{0, 1, 2, 3};

} // namespace

/*
 eta <- matrix(c(-0.231792563572526, 0.539682839997113, -0.00460151582956314, 0.435237016528845, 0.983812189660966, -0.239929641131312, 0.554890442639589, 0.869410462211818, -0.575714957434684, 0.303347532171756, -0.748889808077365, -0.465558662544936), 3)
 Sigma <- matrix(c(1.07173376588632, 0.760530258851724, -0.920427236518008, 0.760530258851724, 3.4214999078618, -1.56325086522103, -0.920427236518008, -1.56325086522103, 2.44510218991128), 3)
 which_cat <- 1:4
 n <- NCOL(Sigma)
 */

context("mixed_mult_logit_term works as expected") {
  test_that("the mixed logit log integrand and its derivatives agree") {
    simple_mem_stack<double> mem;
    mixed_mult_logit_term<false> logit_term(eta, which_cat);
    gaussian::rescale_problem<false> prob(Sigma, logit_term);
    std::vector<double> const point{0.185962568968534, 0.452962242998183, -0.259155992884189};
    // Independent R reference for the log integrand.
    expect_true(std::abs(prob.log_integrand(point.data(), mem) - (-6.60961883573595)) < 1e-8);
    expect_true(gaussian::check_adaptive_derivatives(
      prob, {point, std::vector<double>(n_vars, 0.)}, mem, 0, {}, 1e-9, 1e-8).passed());
  }

  test_that("eval works and so does the gradient") {
    /*
     brute_ests <- apply(mvtnorm::rmvnorm(1e5, sigma = Sigma), 1L, \(u){
     exp_lp <- exp(eta + u)
     denom <- 1 + colSums(exp_lp)
     num <- mapply(
     \(i, j) if(i == 1L) 1 else exp_lp[i - 1L, j], i = which_cat,
     j = 1:NCOL(eta))
     prod(num / denom)
     })
     dput(3 * sd(brute_ests) / sqrt(length(brute_ests)))
     dput(mean(brute_ests))


     fn <- \(x){
     e <- x[seq_along(eta)] |> matrix(nrow = NROW(eta))

     S <- matrix(0, NROW(Sigma), NROW(Sigma))
     S[upper.tri(S, TRUE)] <- tail(x, -length(e))
     S[lower.tri(S)] <- t(S)[lower.tri(S)]

     quadLik::mixed_mult_logit_term(
     eta = e, Sigma = S, which_category = which_cat - 1L,
     order = 15L)
     }
     num_grad <- numDeriv::grad(fn, c(eta, Sigma[upper.tri(Sigma, TRUE)]),
     method.args = list(r = 6, eps = 1e-1))

     d_V <- matrix(0, NROW(Sigma), NCOL(Sigma))
     d_V[upper.tri(Sigma, TRUE)] <- tail(num_grad, 2 * 3)
     d_V[upper.tri(Sigma)] <- d_V[upper.tri(Sigma)] / 2
     d_V[lower.tri(Sigma)] <- t(d_V)[lower.tri(Sigma)]

     c(head(num_grad, -2 * 3), d_V) |> dput()
     */
    constexpr double true_fn{0.0014209655948192},
                      eps_fn{4.24977676906005e-06},
                   true_gr[]{-0.00024007729819535, -0.000416804855159174, -0.000455000708495158, 0.00106286963865587, -0.000496899238879953, -0.000313932907303394, -0.000424382636099625, 0.000944229451364074, -0.000249489926266853, -0.000486418895999847, -0.000166064107058078, 0.00104306315468486, -0.000262350232894601, 9.46575402741063e-05, 1.90396810673787e-05, 9.46575402741063e-05, -0.000145419375861095, -1.65276520883059e-05, 1.90396810673787e-05, -1.65276520883059e-05, -0.000145290030872598};

    simple_mem_stack<double> mem;
    auto const dat = gaussian::hermite_rule(15);

    {
      mixed_mult_logit_term<false> mult_term(eta, which_cat);
      gaussian::rescale_problem<false> prob_resclaed(Sigma, mult_term);
      gaussian::adaptive_problem prob(prob_resclaed, mem);

      auto res = integrate(dat, prob, mem);
      expect_true(res.size() == 1);
      expect_true(std::abs(res[0] - true_fn) < eps_fn);
    }

    mixed_mult_logit_term<true> mult_term(eta, which_cat);
    gaussian::rescale_problem<true> prob(Sigma, mult_term);
    gaussian::adaptive_problem prob_adap(prob, mem);

    auto res = integrate(dat, prob_adap, mem);

    size_t const n_grad = std::distance(std::begin(true_gr), std::end(true_gr));
    expect_true(res.size() == 1 + n_grad);

    size_t const fixef_shift{mult_term.n_out()};
    expect_true(std::abs(res[0] - true_fn) < eps_fn);
    for(size_t i = 0; i < fixef_shift; ++i)
      expect_true
        (std::abs(res[i + 1] - true_gr[i]) < 1e-4 * std::abs(true_gr[i]));
    for(size_t i = fixef_shift; i < n_grad; ++i)
      expect_true
        (std::abs(res[i + 1] - true_gr[i]) < 1e-3 * std::abs(true_gr[i]));
  }
}
