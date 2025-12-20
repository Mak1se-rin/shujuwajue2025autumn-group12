import sys
import xml.etree.ElementTree as ET

def clean_pubmed(in_path, out_path):
    it = ET.iterparse(in_path, events=("start", "end"))
    # get root element and its tag
    for event, elem in it:
        if event == 'start':
            root_tag = elem.tag
            break
    # reopen iterator (simpler: create a new iterator)
    it = ET.iterparse(in_path, events=("end",))

    with open(out_path, 'w', encoding='utf-8') as out:
        out.write('<?xml version="1.0" encoding="utf-8"?>\n')
        out.write(f'<{root_tag}>\n')

        for event, elem in it:
            tag = elem.tag
            # target individual article-like blocks (common tag name)
            if tag.endswith('PubmedArticle') or tag == 'PubmedArticle':
                out.write(f'  <{elem.tag}>\n')
                # find possible title nodes
                title = elem.find('.//Title') or elem.find('.//ArticleTitle')
                abstract = elem.find('.//AbstractText') or elem.find('.//Abstract')
                if title is not None:
                    out.write(ET.tostring(title, encoding='unicode'))
                if abstract is not None:
                    out.write(ET.tostring(abstract, encoding='unicode'))
                out.write(f'  </{elem.tag}>\n')
                # free memory
                elem.clear()
        out.write(f'</{root_tag}>\n')

if __name__ == '__main__':
    if len(sys.argv) < 3:
        print('Usage: keep_title_abstract.py <input.xml> <output.xml>')
        sys.exit(2)
    in_path = sys.argv[1]
    out_path = sys.argv[2]
    clean_pubmed(in_path, out_path)
