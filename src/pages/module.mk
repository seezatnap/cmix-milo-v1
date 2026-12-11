# Tests of the page subsystem also link the census module (tests/pages_census.cpp
# runs both census stages through the page hooks). The pages objects themselves
# do not depend on census.
DEPS_pages := census
