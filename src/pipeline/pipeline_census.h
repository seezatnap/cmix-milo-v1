// pipeline_census.h - the census template stage as pages hooks (SPEC 5
// "Position in the pipeline"): the census side works on XML page records, so
// the hooks go through pages::xml_page_transform.  Shared by pipeline_enc.cpp
// and pipeline.cpp (not a public header).
#pragma once
#include <string>
#include <vector>

#include "census/census.h"
#include "pages/pages.h"

namespace pipeline {

struct CensusCtx {
  std::string line, pseudo;  // census line (ends with LF), raw pseudo-article
  census::TemplateStats ts;
};

inline bool CensusSplitXml(void* c, const std::string& in, std::string& out) {
  CensusCtx* x = static_cast<CensusCtx*>(c);
  x->ts = census::TemplateStats();
  return census::template_split(in, out, x->line, x->pseudo, &x->ts);
}
inline bool CensusRestoreXml(void* c, const std::string& in, std::string& out) {
  CensusCtx* x = static_cast<CensusCtx*>(c);
  return census::template_restore(in, x->line, x->pseudo, out);
}
inline bool CensusHook(void* c, std::vector<pages::Page>& st, const pages::ClassBounds&) {
  return pages::xml_page_transform(st, CensusSplitXml, c);
}
inline bool CensusUnhook(void* c, std::vector<pages::Page>& st, const pages::ClassBounds&) {
  return pages::xml_page_transform(st, CensusRestoreXml, c);
}

}  // namespace pipeline
