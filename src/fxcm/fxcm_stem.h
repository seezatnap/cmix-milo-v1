// fxcm_stem.h - modified Porter2 English stemmer with word-type classification
// (SPEC ch. 8 "The English stemmer and word classes").
#pragma once
#include <cstdint>

namespace fxcm {

enum WordType : uint32_t {
  WT_Verb = 1u << 0,
  WT_Noun = 1u << 1,
  WT_Adjective = 1u << 2,
  WT_Plural = 1u << 3,
  WT_PresentParticiple = (1u << 4) | WT_Verb,
  WT_PastTense = (1u << 5) | WT_Verb,
  WT_AdjectiveSuperlative = (1u << 5) | WT_Adjective,
  WT_AdjectiveWithout = (1u << 6) | WT_Adjective,
  WT_AdjectiveFull = (1u << 7) | WT_Adjective,
  WT_AdverbOfManner = 1u << 8,
  WT_Suffix = 1u << 9,
  WT_Prefix = 1u << 10,
  WT_Male = 1u << 11,
  WT_Female = 1u << 13,
  WT_Article = 1u << 14,
  WT_Conjunction = 1u << 15,
  WT_Adposition = 1u << 16,
  WT_Number = 1u << 17,
  WT_Preposition = 1u << 18,
  WT_ConjunctiveAdverb = 1u << 19,
  WT_Pronoun = 1u << 20,
};

// Stems letters[0..len) in place (lower-case a..z, apostrophe, hyphen).  Returns the stem
// hash; type receives the type bit set.  allowAux: auxiliary-verb list enabled.
uint32_t stemWord(char* letters, int& len, uint32_t& type, bool allowAux);

int getWT(uint32_t type);   // 4-bit reduction
int getWT3(uint32_t type);  // 0..21 reduction

}  // namespace fxcm
