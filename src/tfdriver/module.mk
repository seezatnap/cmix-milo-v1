# src/tfdriver: the coder-side transformer driver (SPEC ch.11).  census: only for the
# header-only CensusAutomatonFeed adapter (tfdriver/census_feed.h) and its test.
DEPS_tfdriver     := tf dict pages ppmd census
CXXFLAGS_tfdriver := -fno-fast-math
