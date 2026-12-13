#include <RcppArmadillo.h>
#include <quadLik/gaussian/genz-keister-cache.h>
#include <testthat.h>
#include <thread>

context("Concurrent Genz-Keister cache") {
  test_that("handles survive clearing, eviction and concurrent use") {
    using namespace quadLik;
    gaussian::clear_genz_keister_cache();
    auto first = gaussian::cached_genz_keister(3, 5);
    expect_true(first == gaussian::cached_genz_keister(3, 5));
    expect_true(first != gaussian::cached_genz_keister(3, 5, 7));
    gaussian::clear_genz_keister_cache();
    expect_true(first != gaussian::cached_genz_keister(3, 5));
    expect_true(first->n_points() == gaussian::make_genz_keister_grid(3, 5).n_points());

    gaussian::detail::gk_cache small(1000);
    gaussian::detail::gk_cache::local_hits last;
    auto a = small.get({1,1,1}, &last);
    for(size_t batch = 2; batch < 16; ++batch) small.get({1,1,batch}, nullptr);
    expect_true(a != small.get({1,1,1}, &last));
    auto large = small.get({5,7,128}, &last);
    expect_true(large != small.get({5,7,128}, &last));

    std::shared_ptr<const gaussian::genz_keister_grid> worker;
    gaussian::clear_genz_keister_cache();
    std::thread other([&] { worker = gaussian::cached_genz_keister(5,7); });
    auto main = gaussian::cached_genz_keister(5,7);
    other.join();
    expect_true(main == worker);
    std::thread clear_other([] { gaussian::clear_genz_keister_cache(); });
    clear_other.join();
    expect_true(main != gaussian::cached_genz_keister(5,7));
    expect_true(main->n_points() == 2033);
    std::thread release([] { for(int i=0; i<128; ++i) gaussian::clear_genz_keister_cache(); });
    bool valid = true;
    for(int i=0; i<128; ++i) valid &= gaussian::cached_genz_keister(5,7)->n_points() == 2033;
    release.join();
    expect_true(valid);
    gaussian::clear_genz_keister_cache();
  }
}
