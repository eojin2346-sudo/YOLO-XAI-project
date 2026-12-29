"""RoadDamageDataset(VOC XML) 읽기."""

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import NamedTuple


class VocObject(NamedTuple):
    name: str
    xmin: float
    ymin: float
    xmax: float
    ymax: float


def annotation_files(raw_dir, gov):
    """지자체 하나의 XML 목록. macOS가 만든 '._*' 같은 숨김 파일은 제외한다."""
    ann_dir = Path(raw_dir) / gov / "Annotations"
    return sorted(p for p in ann_dir.glob("*.xml") if not p.name.startswith("."))


def read_annotation(xml_path):
    """XML 하나를 읽어 (width, height, [VocObject, ...])를 돌려준다."""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    objects = []
    for obj in root.iter("object"):
        box = obj.find("bndbox")
        coords = (float(box.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        objects.append(VocObject(obj.find("name").text, *coords))
    return float(size.find("width").text), float(size.find("height").text), objects


def find_broken_xml(raw_dir, municipalities):
    """파싱할 수 없는 XML의 [(경로, 오류), ...] 목록. 파일을 지우지는 않는다."""
    broken = []
    for gov in municipalities:
        for path in annotation_files(raw_dir, gov):
            try:
                ET.parse(path)
            except ET.ParseError as e:
                broken.append((path, e))
    return broken
