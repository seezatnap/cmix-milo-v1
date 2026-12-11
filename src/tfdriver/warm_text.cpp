// warm_text.cpp -- a built-in page for the optional start-up warm-up of the fast-weight head
// (Driver::WarmUp).  Written for this project (clean-room, not taken from any corpus); it only
// has to look like a typical encyclopedia page record of the dump: XML head, a lead with bold
// title and links, an infobox-like template, sections, a list, references, categories and
// interlanguage links.
//
// Owner ruling (Hutter Prize rules): static bytes count toward the score, so the text is only
// compiled in with -DTFDRIVER_WARM_TEXT; otherwise WarmText() is empty and WarmUp() does
// nothing.  Measured value: see the report (fast weights: -0.2..-1.2% of the fw row on 4-16 KB
// samples for ~1,170 rows; nothing on enwik9).
#include "internal.h"

namespace tfdriver {

#ifndef TFDRIVER_WARM_TEXT
const char* WarmText() { return ""; }
#else
const char* WarmText() {
  return
      "  <page>\n"
      "    <title>Elm River</title>\n"
      "    <id>412733</id>\n"
      "    <revision>\n"
      "      <id>38811902</id>\n"
      "      <timestamp>2006-02-11T17:42:05Z</timestamp>\n"
      "      <contributor>\n"
      "        <username>Riverbank</username>\n"
      "        <id>118204</id>\n"
      "      </contributor>\n"
      "      <comment>expanded history section, added references</comment>\n"
      "      <text xml:space=\"preserve\">{{Infobox River\n"
      "| name = Elm River\n"
      "| length = 214 km (133 mi)\n"
      "| source = [[Lake Harrow]]\n"
      "| mouth = [[Atlantic Ocean]]\n"
      "| basin_countries = [[United States]]\n"
      "}}\n"
      "The '''Elm River''' is a [[river]] in the [[United States]], flowing about 214 kilometres "
      "from [[Lake Harrow]] to the [[Atlantic Ocean]]. It was named by early [[England|English]] "
      "settlers for the elm trees that once lined its banks. The river is an important source of "
      "[[water supply]] for several towns, and its valley has been farmed since the "
      "[[18th century]].\n"
      "\n"
      "==History==\n"
      "The first European settlement on the river was founded in [[1712]] by a group of farmers "
      "from [[Massachusetts]]. During the [[American Revolutionary War]], the river formed part of "
      "the boundary between two militia districts. In the [[19th century]] a series of mills was "
      "built along its lower course, and by [[1850]] the town of Millford had become a centre of "
      "the [[textile]] industry.&lt;ref&gt;Smith, John (1998). ''A History of the Elm Valley''. "
      "Boston: Harbor Press. p. 45.&lt;/ref&gt;\n"
      "\n"
      "A severe [[flood]] in [[1938]] destroyed many of the mills, and the state later built a "
      "[[dam]] near the town of Carver to control the water level.\n"
      "\n"
      "==Geography==\n"
      "The river rises at an elevation of 310 m (1,017 ft) and drops slowly through a wide valley. "
      "Its main tributaries are:\n"
      "* [[Stony Brook (Elm River)|Stony Brook]]\n"
      "* the North Branch\n"
      "* [[Cedar Creek]]\n"
      "\n"
      "==Wildlife==\n"
      "The river is home to more than 40 species of [[fish]], including [[brook trout]] and "
      "[[American eel]]s. &quot;The valley is one of the richest habitats in the region,&quot; "
      "according to a 2004 survey.&lt;ref&gt;[http://www.example.org/survey Elm Valley "
      "survey]&lt;/ref&gt;\n"
      "\n"
      "==See also==\n"
      "*[[List of rivers of the United States]]\n"
      "\n"
      "==References==\n"
      "&lt;references/&gt;\n"
      "\n"
      "==External links==\n"
      "*[http://www.example.org/ Elm River Watershed Council]\n"
      "\n"
      "[[Category:Rivers of the United States]]\n"
      "[[Category:Geography of Massachusetts]]\n"
      "\n"
      "[[de:Elm River]]\n"
      "[[fr:Elm River]]</text>\n"
      "    </revision>\n"
      "  </page>\n";
}

#endif

}  // namespace tfdriver
