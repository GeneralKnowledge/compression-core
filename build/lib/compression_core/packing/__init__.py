"""Containers. CCF1 is current; NQC1 and PCM1 are legacy formats kept for reading
(and writing, to reproduce old results) until every dependent experiment has moved.
`container.load` reads any of them; `container.convert` rewrites to CCF1 and refuses
if the contents would change."""
