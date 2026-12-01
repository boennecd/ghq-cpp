#include <ghqCpp/simple-mem-stack.h>
#include <testthat.h>

#include <stdexcept>
#include <type_traits>
#include <utility>

namespace {

using stack_type = ghqCpp::simple_mem_stack<double>;
using guard_type = decltype(std::declval<stack_type &>().set_mark_raii());

static_assert(!std::is_copy_constructible_v<guard_type>);
static_assert(!std::is_move_constructible_v<guard_type>);

} // namespace

context("Scratch stack guards") {
  test_that("Nested guards rewind to the enclosing mark") {
    stack_type mem;
    double * const first = mem.get(1);
    {
      const auto outer = mem.set_mark_raii();
      double * const second = mem.get(1);
      {
        const auto inner = mem.set_mark_raii();
        double * const third = mem.get(1);
        mem.reset_to_mark();
        expect_true(mem.get(1) == third);
      }
      expect_true(mem.get(1) == second);
    }
    expect_true(mem.get(1) == first);
  }

  test_that("Guards rewind during exception unwinding") {
    stack_type mem;
    const auto outer = mem.set_mark_raii();
    double * const before = mem.get(1);
    try {
      const auto inner = mem.set_mark_raii();
      mem.get(1);
      throw std::runtime_error("Unwind the inner guard");
    } catch (std::runtime_error const &) {
      expect_true(mem.get(1) == before);
    }
  }
}
