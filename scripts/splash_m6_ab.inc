// Inserted into the upstream tiles benchmark after its warmup.
// Disable only our calibration field to recover the upstream plan in the same process.
{
  using namespace splash::ops;
  auto stock = plans.calibration();
  if (stock.moe.prefill35BChainedRows != 341 || gguf.stream)
    throw std::runtime_error("expected patched 12-core Apple M6 and resident experts");
  stock.moe.prefill35BChainedRows = 0;
  const auto prefill = StepKind::Prefill;
  const auto baseline = [&](uint32_t rows) {
    return MoE::plan(shape, rows, selectMoe(stock, Int8Activations::On, prefill, shape, routerFormat, rows));
  };
  // Check the full selection interval, including the boundary with wide down.
  for (uint32_t rows = 1; rows <= 2048; ++rows) {
    const auto a = baseline(rows).configuration();
    const auto b = plans.moe(shape, routerFormat, rows, prefill).configuration();
    const bool change = rows >= 257 && rows <= 341;
    if (a.chainedPasses != (rows <= 256) || b.chainedPasses != (rows <= 341) ||
        a.downColumnTiles != b.downColumnTiles || a.matrixTile != b.matrixTile ||
        a.expertTile != b.expertTile || a.int8Passes != b.int8Passes ||
        (change && (!b.matrixTile || b.downColumnTiles != 1)))
      throw std::runtime_error("unexpected plan change");
  }
  for (uint32_t seed : {41u, 53u, 67u})
    for (uint32_t rows : {256u, 257u, 288u, 320u, 341u, 342u})
      for (auto routing : {Routing::Random, Routing::Pooled}) {
        local.seed(seed * 65536u + rows);
        const auto a = layers(baseline(rows), routing, 16);
        local.seed(seed * 65536u + rows);
        const auto b = layers(plans.moe(shape, routerFormat, rows, prefill), routing, 16);
        const auto n = a.buffers.size();
        const auto da = a.graph.dispatches().size(), db = b.graph.dispatches().size();
        if (n != b.buffers.size() || da != db + (rows > 256 && rows < 342 ? n : 0))
          throw std::runtime_error("unexpected dispatch count");
        const auto measure = [&](const Layers &run) {
          const auto us = backend.submitCommandAsync(run.graph.dispatches()).wait().gpuSeconds * 1e6 / n;
          if (!std::isfinite(us) || us <= 0) throw std::runtime_error("invalid GPU time");
          return us;
        };
        for (uint32_t round = 0; round < rounds + 2; ++round) {
          const bool reverse = (round + seed / 2) % 2;
          const auto first = measure(reverse ? b : a);
          const auto second = measure(reverse ? a : b);
          for (size_t l = 0; l < n; ++l) {
            const auto &x = a.buffers[l], &y = b.buffers[l];
            const auto bytes = rows * H * sizeof(__bf16);
            if (std::memcmp(x.input.contents(), y.input.contents(), bytes) ||
                std::memcmp(x.scratch.selectedExperts.contents(), y.scratch.selectedExperts.contents(),
                            rows * shape.routesPerToken() * sizeof(uint32_t)) ||
                std::memcmp(x.output.contents(), y.output.contents(), bytes))
              throw std::runtime_error("input, routing or BF16 output mismatch");
            if (!round) {
              const auto *out = static_cast<const __bf16 *>(x.output.contents());
              double energy = 0;
              for (size_t i = 0; i < rows * H; ++i) energy += double(out[i]) * double(out[i]);
              if (!std::isfinite(energy) || energy == 0) throw std::runtime_error("invalid reference");
            }
          }
          if (round >= 2)
            printf("AB,%s,%s,%u,%u,%s,%u,%s,%zu,%zu,%.3f,%.3f\n", fmtName(gateUpFormat),
                   fmtName(downFormat), seed, rows, routing == Routing::Random ? "random" : "pooled",
                   round - 1, reverse ? "BA" : "AB", da / n, db / n, reverse ? second : first,
                   reverse ? first : second);
        }
      }
  return 0;
}
