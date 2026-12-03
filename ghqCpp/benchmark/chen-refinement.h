#ifndef GHQCPP_BENCHMARK_CHEN_H
#define GHQCPP_BENCHMARK_CHEN_H
#include <ghqCpp/genz-keister.h>
#include <map>
#include <set>
#include <unordered_map>
#include <cstdint>

namespace chen {
using index = std::vector<unsigned>;
using key = std::uint32_t;
using namespace ghqCpp;
using namespace ghqCpp::detail;

// Enumerate either the tensor support of a difference or its newly born nodes.
// Five bits encode one of the 31 signed abscissae for each coordinate.
template<class Callback>
void visit(index const &levels, bool births, size_t axis, key id, double weight, Callback &callback) {
  if(axis == levels.size()) {
    callback(id, weight);
    return;
  }
  unsigned l = levels[axis];
  unsigned begin = births && l ? gk_half_size[l - 1] : 0;
  static const double normalizer = 1 / std::sqrt(std::acos(-1.));
  for(unsigned t = begin; t < gk_half_size[l]; ++t) {
    double delta = normalizer * (gk_weights[l][t] - (l ? gk_weights[l - 1][t] : 0.));
    unsigned pos = t ? 2 * t - 1 : 0;
    visit(levels, births, axis + 1, (id << 5) | pos, weight * delta, callback);
    if(t) visit(levels, births, axis + 1, (id << 5) | (pos + 1), weight * delta, callback);
  }
}

struct trial {
  std::vector<double> value;
  size_t points, accepted, frontier;
};

class evaluator {
  ghq_problem const &problem;
  simple_mem_stack<double> &mem;
  std::unordered_map<key, size_t> offsets;
  std::vector<double> values;

public:
  evaluator(ghq_problem const &problem, simple_mem_stack<double> &mem) : problem(problem), mem(mem) {}
  size_t size() const { return offsets.size(); }

  // Downward closure guarantees that all older nodes are already in the cache.
  std::vector<double> difference(index const &levels) {
    size_t const d = levels.size(), outputs = problem.n_out();
    std::vector<key> fresh;
    auto collect = [&](key id, double) { fresh.push_back(id); };
    visit(levels, true, 0, 0, 1., collect);
    for(size_t start = 0; start < fresh.size(); start += 128) {
      size_t const n = std::min<size_t>(128, fresh.size() - start);
      std::vector<double> x(n * d), out(n * outputs);
      for(size_t i = 0; i < n; ++i) {
        key id = fresh[start + i];
        for(size_t j = d; j-- > 0; id >>= 5) {
          unsigned code = id & 31;
          x[j*n + i] = std::sqrt(2.) * gk_abscissae[(code + 1)/2] *
            (code && code % 2 == 0 ? -1. : 1.);
        }
      }
      auto marker = mem.set_mark_raii();
      problem.eval(x.data(), n, out.data(), mem);
      for(size_t i = 0; i < n; ++i) {
        offsets.emplace(fresh[start + i], values.size());
        for(size_t j = 0; j < outputs; ++j) values.push_back(out[j*n + i]);
      }
    }
    std::vector<double> result(outputs);
    auto sum = [&](key id, double w) {
      auto offset = offsets.at(id);
      for(size_t j = 0; j < outputs; ++j) result[j] += w * values[offset + j];
    };
    visit(levels, false, 0, 0, 1., sum);
    return result;
  }
};

inline bool admissible(index candidate, std::set<index> const &accepted) {
  for(auto &l : candidate) if(l) {
    --l;
    if(!accepted.count(candidate)) return false;
    ++l;
  }
  return true;
}
inline size_t shell_size(index const &levels) {
  size_t n = 1;
  for(unsigned l : levels) if(l) n *= 2 * (gk_half_size[l] - gk_half_size[l - 1]);
  return n;
}

// Chen (2018), Algorithm 1. Explore all axes of these small finite-dimensional
// fixtures. Reserve the entire new frontier before scoring it, for order-neutral
// budget accounting. Return the sum over accepted indices as in the paper.
inline trial integrate(ghq_problem const &model, simple_mem_stack<double> &mem,
                       size_t budget, std::vector<double> const &scale) {
  if(!budget || model.n_vars() < 1 || model.n_vars() > 5 || scale.size() != model.n_out())
    throw std::invalid_argument("Invalid Chen benchmark shape or budget");
  evaluator eval(model, mem);
  index last(model.n_vars(), 0);
  std::set<index> accepted{last};
  struct candidate { std::vector<double> delta; double score; };
  std::map<index, candidate> frontier;
  auto sum = eval.difference(last);
  for(;;) {
    std::vector<index> additions;
    size_t cost = 0;
    for(size_t j = 0; j < last.size(); ++j) {
      auto next = last;
      if(++next[j] == 7 || accepted.count(next) || frontier.count(next) ||
         !admissible(next, accepted)) continue;
      cost += shell_size(next);
      additions.push_back(next);
    }
    if(cost > budget - eval.size()) break;
    for(auto const &next : additions) {
      auto delta = eval.difference(next);
      double score = 0;
      for(size_t i = 0; i < delta.size(); ++i)
        score = std::max(score, std::abs(delta[i]) * scale[i]);
      frontier.emplace(next, candidate{std::move(delta), score});
    }
    if(frontier.empty()) break;
    auto best = std::max_element(frontier.begin(), frontier.end(), [](auto const &a, auto const &b) {
      return a.second.score < b.second.score;
    });
    last = best->first;
    accepted.insert(last);
    for(size_t i = 0; i < sum.size(); ++i) sum[i] += best->second.delta[i];
    frontier.erase(best);
  }
  model.post_process(sum.data(), mem);
  return {sum, eval.size(), accepted.size(), frontier.size()};
}
} // namespace chen
#endif
