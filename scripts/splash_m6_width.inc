// 1 = separate, 4 = separate with wide down, 0 = chained.
// Use all six timing orders equally often to balance thermal and order effects.
{
  using namespace splash::ops;
  if (gguf.stream || rounds % 6) throw std::runtime_error("require resident experts and complete cycles");
  for (uint32_t seed : {41u, 53u, 67u})
    for (uint32_t rows : {288u, 341u, 342u, 384u, 512u, 768u, 1024u, 2048u})
      for (auto routing : {Routing::Random, Routing::Pooled}) {
        const auto stock = plans.moe(shape, routerFormat, rows, StepKind::Prefill).configuration();
        if (!stock.matrixTile || stock.chainedPasses || stock.downColumnTiles != (rows < 342 ? 1 : 4))
          throw std::runtime_error("unexpected stock plan; use unmodified Splash 1.9.0 on 12-core M6");
        std::vector<Layers> runs;
        for (int width : {1, 4, 0}) {
          auto config = stock;
          config.chainedPasses = width == 0;
          config.downColumnTiles = width ? width : 1;
          local.seed(seed * 65536u + rows);
          runs.push_back(layers(MoE::plan(shape, rows, config), routing, 16));
        }
        std::array<int,3> order{0,1,2};
        for (uint32_t r = 0; r < rounds + 2; ++r) {
          std::array<double,3> us{};
          for (int j : order) {
            const auto &run = runs[j];
            us[j] = backend.submitCommandAsync(run.graph.dispatches()).wait().gpuSeconds * 1e6 / run.buffers.size();
            if (!(us[j] > 0 && std::isfinite(us[j]))) throw std::runtime_error("invalid timing");
          }
          for (size_t i = 0; i < runs[0].buffers.size(); ++i) {
            const auto &x = runs[0].buffers[i];
            for (int j : {1,2}) {
              const auto &y = runs[j].buffers[i];
              if (std::memcmp(x.input.contents(), y.input.contents(), rows*H*2) ||
                  std::memcmp(x.scratch.selectedExperts.contents(), y.scratch.selectedExperts.contents(),
                              rows*shape.routesPerToken()*sizeof(uint32_t)) ||
                  std::memcmp(x.output.contents(), y.output.contents(), rows*H*2))
                throw std::runtime_error("input, routing or output mismatch");
            }
            if (!r) {
              const auto *out = static_cast<const __bf16 *>(x.output.contents());
              double sum = 0;
              for (size_t k = 0; k < rows*H; ++k) sum += double(out[k])*double(out[k]);
              if (!(sum > 0 && std::isfinite(sum))) throw std::runtime_error("invalid reference");
            }
          }
          if (r >= 2) printf("WIDTH,%s,%s,%u,%u,%s,%u,%d%d%d,%.3f,%.3f,%.3f\n",
            fmtName(gateUpFormat), fmtName(downFormat), seed, rows, routing == Routing::Random ? "random" : "pooled",
            r-1, order[0], order[1], order[2], us[0], us[1], us[2]);
          std::next_permutation(order.begin(),order.end());
        }
      }
  return 0;
}
