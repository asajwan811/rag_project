import pypdf, sys
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
path = sys.argv[1]
reader = pypdf.PdfReader(path)
docs = []
for i, page in enumerate(reader.pages):
    text = page.extract_text() or ''
    docs.append(Document(page_content=text, metadata={'page': i, 'source_file': 'test.pdf'}))
print('Pages loaded:', len(docs))
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)
print('Chunks:', len(chunks))
for c in chunks[:3]:
    print('Metadata:', c.metadata)
