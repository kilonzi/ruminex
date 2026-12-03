use std::fs;
use std::path::Path;

use tantivy::collector::TopDocs;
use tantivy::query::{AllQuery, BooleanQuery, Occur, Query, QueryParser, TermQuery};
use tantivy::schema::{Field, IndexRecordOption, Schema, Value, STORED, STRING, TEXT};
use tantivy::{doc, Index, IndexReader, IndexWriter, ReloadPolicy, TantivyDocument, Term};

use crate::error::Result;
use crate::types::{Metadata, SpanRecord};
use crate::vectors::bucket_dir_name;

const WRITER_HEAP_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct LexicalHit {
    pub span_id: String,
    pub bm25_score: f32,
}

pub struct BucketLexicalIndex {
    index: Index,
    reader: IndexReader,
    writer: IndexWriter,
    f_span_id: Field,
    f_key: Field,
    f_version_id: Field,
    f_text: Field,
    f_metadata_kv: Field,
}

impl BucketLexicalIndex {
    pub fn open(store_root: &Path, bucket: &str) -> Result<Self> {
        let dir = store_root.join("indexes").join(bucket_dir_name(bucket));
        fs::create_dir_all(&dir)?;

        let mut schema_builder = Schema::builder();
        let f_span_id = schema_builder.add_text_field("span_id", STRING | STORED);
        let f_key = schema_builder.add_text_field("key", STRING | STORED);
        let f_version_id = schema_builder.add_text_field("version_id", STRING | STORED);
        let f_text = schema_builder.add_text_field("text", TEXT);
        let f_metadata_kv = schema_builder.add_text_field("metadata_kv", STRING);
        let schema = schema_builder.build();

        let index = if dir.join("meta.json").exists() {
            Index::open_in_dir(&dir)?
        } else {
            Index::create_in_dir(&dir, schema)?
        };

        let writer = index.writer(WRITER_HEAP_BYTES)?;
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()?;

        Ok(Self {
            index,
            reader,
            writer,
            f_span_id,
            f_key,
            f_version_id,
            f_text,
            f_metadata_kv,
        })
    }

    pub fn index_spans(&mut self, spans: &[(SpanRecord, String)]) -> Result<()> {
        if spans.is_empty() {
            return Ok(());
        }
        for (span, full_text) in spans {
            let mut document = doc!(
                self.f_span_id => span.span_id.as_str(),
                self.f_key => span.source_ref.key.as_str(),
                self.f_version_id => span.source_ref.version_id.as_str(),
                self.f_text => full_text.as_str(),
            );
            for (k, v) in &span.metadata {
                document.add_text(self.f_metadata_kv, format!("{k}={v}"));
            }
            self.writer.add_document(document)?;
        }
        self.writer.commit()?;
        self.reader.reload()?;
        Ok(())
    }

    pub fn search(
        &self,
        query_str: &str,
        filters: &Metadata,
        limit: usize,
    ) -> Result<Vec<LexicalHit>> {
        if limit == 0 {
            return Ok(Vec::new());
        }

        let searcher = self.reader.searcher();
        let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::new();

        for (k, v) in filters {
            let term = Term::from_field_text(self.f_metadata_kv, &format!("{k}={v}"));
            clauses.push((
                Occur::Must,
                Box::new(TermQuery::new(term, IndexRecordOption::Basic)),
            ));
        }

        let trimmed = query_str.trim();
        if trimmed.is_empty() {
            clauses.push((Occur::Must, Box::new(AllQuery)));
        } else {
            let query_parser = QueryParser::for_index(&self.index, vec![self.f_text]);
            // Lenient parsing prevents punctuation in natural language queries from failing
            let cleaned = sanitize_query_tokens(trimmed);
            if cleaned.is_empty() {
                clauses.push((Occur::Must, Box::new(AllQuery)));
            } else {
                let (parsed, _errs) = query_parser.parse_query_lenient(&cleaned);
                clauses.push((Occur::Must, parsed));
            }
        }

        let final_query = BooleanQuery::new(clauses);
        let top_docs = searcher.search(&final_query, &TopDocs::with_limit(limit))?;

        let mut hits = Vec::with_capacity(top_docs.len());
        for (score, doc_addr) in top_docs {
            let retrieved: TantivyDocument = searcher.doc(doc_addr)?;
            if let Some(span_id) = retrieved
                .get_first(self.f_span_id)
                .and_then(|v| v.as_str())
            {
                hits.push(LexicalHit {
                    span_id: span_id.to_string(),
                    bm25_score: score,
                });
            }
        }

        Ok(hits)
    }
}

fn sanitize_query_tokens(q: &str) -> String {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in q.chars() {
        if ch.is_alphanumeric() || ch == '_' || ch == '-' {
            cur.push(ch);
        } else if !cur.is_empty() {
            tokens.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens.join(" ")
}
