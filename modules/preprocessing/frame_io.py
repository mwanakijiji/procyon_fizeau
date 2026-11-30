"""
Reading and writing single detector frames between preprocessing stages.

Every stage keeps the original FITS header (so ``LBT_PARA`` etc. survive to the end),
records the stage in ``RED_STEP``, and stores the data as float32.

The raw LMIRcam headers are divided into sections by COMMENT triplets
(``----`` / section name / ``----``), the last one being ``lmircam``. Every keyword the
pipeline writes goes into its own ``reduction`` section, placed directly below ``lmircam``
(``set_reduction_keys``).
"""

import numpy as np
from astropy.io import fits

# keywords that describe the raw (integer, 3D) data and must not be copied onto float frames
_RAW_ONLY_KEYS = ("BZERO", "BSCALE", "BLANK", "NAXIS3")

# header section holding the pipeline's keywords, and the section it is placed below
REDUCTION_SECTION = "reduction"
PARENT_SECTION = "lmircam"
# separator line of the section triplets, as in the raw LMIRcam headers
_SECTION_RULE = "-" * 24
# every keyword the pipeline writes; frames written before the reduction section existed
# have these right after the lmircam keywords, and they are moved into the section
PIPELINE_KEYS = ("RED_STEP", "PSFMASKR", "PCABASIS", "RAMPMED", "NODN", "NODFRST", "NODLAST",
                 "CUTSIZE", "STARX", "STARY", "CUTX0", "CUTY0", "REGDX", "REGDY")


def _is_rule(card):
    '''
    Whether ``card`` is a section separator (a COMMENT card of dashes only).

    INPUTS:
    - card (Card): Header card

    OUTPUTS:
    - is_rule (bool)
    '''
    text = str(card.value).strip()
    return card.keyword == "COMMENT" and len(text) > 0 and set(text) == {"-"}


def _section_starts(header):
    '''
    Positions and names of the section triplets in ``header``.

    INPUTS:
    - header (Header): FITS header

    OUTPUTS:
    - starts (list of tuple): ``(index of the first separator card, lower-case name)``
    '''
    cards = header.cards
    starts = []
    for i in range(len(cards) - 2):
        if (_is_rule(cards[i]) and cards[i + 1].keyword == "COMMENT"
                and not _is_rule(cards[i + 1]) and _is_rule(cards[i + 2])):
            starts.append((i, str(cards[i + 1].value).strip().lower()))
    return starts


def _find_section(header, name):
    '''
    Card index range of the section ``name`` (case-insensitive).

    INPUTS:
    - header (Header): FITS header
    - name (str): Section name

    OUTPUTS:
    - bounds (tuple or None): ``(start, end)``: ``start`` is the first separator card, ``end``
      the start of the next section (or ``len(header)``); None if there is no such section
    '''
    starts = _section_starts(header)
    for k, (i, sec) in enumerate(starts):
        if sec == name.lower():
            end = starts[k + 1][0] if k + 1 < len(starts) else len(header)
            return i, end
    return None


def set_reduction_keys(header, values):
    '''
    Set pipeline keywords in the ``reduction`` section of ``header`` (in place).

    If the section does not exist yet, it is made at the end of the ``lmircam`` section (at
    the end of the header if there is none), and any ``PIPELINE_KEYS`` already in the header
    are moved into it, in their order. Keys already in the section are updated in place; new
    ones (or ones found elsewhere in the header) go at the end of the section.

    INPUTS:
    - header (Header): FITS header, modified in place
    - values (dict): ``{key: value}`` or ``{key: (value, comment)}``

    OUTPUTS:
    - header (Header): The same header
    '''
    if _find_section(header, REDUCTION_SECTION) is None:
        old = [header.cards[k] for k in PIPELINE_KEYS if k in header]
        old.sort(key=lambda c: header.index(c.keyword))
        old = [fits.Card(c.keyword, c.value, c.comment) for c in old]
        for c in old:
            header.remove(c.keyword, remove_all=True)
        parent = _find_section(header, PARENT_SECTION)
        idx = parent[1] if parent is not None else len(header)
        for j, text in enumerate((_SECTION_RULE, REDUCTION_SECTION, _SECTION_RULE)):
            header.insert(idx + j, ("COMMENT", text))
        for j, c in enumerate(old):
            header.insert(idx + 3 + j, c)

    for key, value in values.items():
        value, comment = value if isinstance(value, tuple) else (value, None)
        start, end = _find_section(header, REDUCTION_SECTION)
        in_section = [i for i in range(start + 3, end) if header.cards[i].keyword == key.upper()]
        if in_section:
            if comment is None:
                header[in_section[0]] = value
            else:
                header[in_section[0]] = (value, comment)
            continue
        if key in header:
            header.remove(key, remove_all=True)
            start, end = _find_section(header, REDUCTION_SECTION)
        header.insert(end, fits.Card(key, value, comment or ""))
    return header


def read_frame(path):
    '''
    Read a 2D frame as float32 with its header.

    INPUTS:
    - path (str): FITS file

    OUTPUTS:
    - data (numpy array): float32 frame
    - header (Header): Primary header
    '''
    with fits.open(path) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float32)
        header = hdul[0].header.copy()
    return data, header


def clean_header(header):
    '''
    Copy of ``header`` without the keywords that only apply to the raw integer cube.

    INPUTS:
    - header (Header): FITS header

    OUTPUTS:
    - header (Header): Cleaned copy
    '''
    header = header.copy()
    for key in _RAW_ONLY_KEYS:
        header.remove(key, ignore_missing=True, remove_all=True)
    return header


def write_frame(path, data, header, red_step, extra=None):
    '''
    Write a frame as float32, with the cleaned header and ``RED_STEP`` set. ``RED_STEP`` and
    ``extra`` go in the ``reduction`` header section (``set_reduction_keys``).

    INPUTS:
    - path (str): Output FITS file
    - data (numpy array): Frame
    - header (Header): Header to carry along
    - red_step (str): Value for ``RED_STEP``
    - extra (dict): Further keywords, ``{key: value}`` or ``{key: (value, comment)}``
    '''
    header = clean_header(header)
    set_reduction_keys(header, {"RED_STEP": red_step, **(extra or {})})
    fits.writeto(path, np.asarray(data, dtype=np.float32), header=header, overwrite=True)
