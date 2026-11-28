Recorded/abridged official schedule fixtures, retrieved 2026-11-22.

fed_recorded.html: full recorded HTTPS response (decoded UTF-8 and saved with
platform newline conventions) from
https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm

mospi_latest.json: unmodified live response from the ministry webpage's public
https://www.mospi.gov.in/api/documents/get-latest-release-calender

mospi_recorded.pdf: unmodified PDF linked by that latest-document response:
https://www.mospi.gov.in/uploads/documents/releaseCalender/1793948871564-ARC%202026-27%20updated%20till%20October%202026.pdf

rbi_excerpt.html and bls_excerpt.html are abridged/transcribed official text in
minimal HTML table markup, not raw successful application downloads. Their text
was inspected at the requested official URLs using web retrieval. Direct Python
retrieval was unavailable/blocked during initial probing. These fixtures test
parser contracts; they do not establish successful live access to those sources.
RBI: https://www.rbi.org.in/Scripts/FS_PressRelease.aspx?prid=62422
BLS: https://www.bls.gov/schedule/news_release/cpi.htm

Dates in tests are fixed. Full regression tests never call these live sources.
