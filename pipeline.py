from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import runpy
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any,Callable

PROJECT_ROOT=Path(__file__).resolve().parent
PYCACHE_DIR=PROJECT_ROOT/".cache"/"pycache"
PYCACHE_DIR.mkdir(parents=True,exist_ok=True)
sys.pycache_prefix=str(PYCACHE_DIR)
os.environ["PYTHONPYCACHEPREFIX"]=str(PYCACHE_DIR)

from project_config import TERMINAL_LOG_PATH


# ========== TERMINAL OUTPUT ==========

OUTPUT_WIDTH=72


class Tee:
    def __init__(self,terminal:Any,log_file:Any)->None:
        self.terminal=terminal
        self.log_file=log_file
        self.log_line=""

    def write(self,data:str)->int:
        self.terminal.write(data)
        self.terminal.flush()

        for char in data:
            if char=="\r":
                self.log_line=""
            elif char=="\n":
                self.log_file.write(self.log_line+"\n")
                self.log_line=""
            else:
                self.log_line+=char

        self.log_file.flush()
        return len(data)

    def flush(self)->None:
        self.terminal.flush()
        self.log_file.flush()

    def finish(self)->None:
        if self.log_line:
            self.log_file.write(self.log_line+"\n")
            self.log_line=""
        self.log_file.flush()

    def isatty(self)->bool:
        return bool(getattr(self.terminal,"isatty",lambda:False)())


def print_section(title:str)->None:
    print(f"\n{'='*OUTPUT_WIDTH}")
    print(title)
    print("="*OUTPUT_WIDTH)


def print_status(status:str,message:str="")->None:
    suffix=f" | {message}" if message else ""
    print(f"[{status}]{suffix}")


# ========== CHECKPOINTS ==========

def stage_done(name:str)->bool:
    def load(path:Path)->Any:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    if name=="discovery":
        from literature_mining.config import PAPERS_PATH

        data=load(PAPERS_PATH)
        return isinstance(data,list) and bool(data)

    if name=="classification":
        from literature_mining.config import CLASSIFIED_PAPERS_PATH,PAPERS_PATH

        raw,classified=load(PAPERS_PATH),load(CLASSIFIED_PAPERS_PATH)
        return isinstance(raw,list) and isinstance(classified,list) and bool(classified) and {str(item.get("doi") or "").lower() for item in raw}=={str(item.get("doi") or "").lower() for item in classified}

    if name=="download":
        from literature_mining.config import ASSET_VERSION,CLASSIFIED_PAPERS_PATH,DOWNLOAD_CATEGORIES,FULL_RECORDS_PATH

        classified,full=load(CLASSIFIED_PAPERS_PATH),load(FULL_RECORDS_PATH)
        if not isinstance(classified,list) or not classified or not isinstance(full,list):
            return False

        full_map={str(item.get("doi") or "").lower():item for item in full}
        for item in classified:
            record=full_map.get(str(item.get("doi") or "").lower())
            if not record:
                return False
            if item.get("category") in DOWNLOAD_CATEGORIES:
                if record.get("download_status")!="parsed" or record.get("asset_version")!=ASSET_VERSION or record.get("asset_error"):
                    return False
            elif record.get("download_status")!="skipped":
                return False
        return True

    if name=="filter":
        from literature_mining.config import FULL_RECORDS_PATH
        from rag.config import RAG_READY_RECORDS_PATH

        data=load(RAG_READY_RECORDS_PATH)
        return isinstance(data,list) and RAG_READY_RECORDS_PATH.exists() and FULL_RECORDS_PATH.exists() and RAG_READY_RECORDS_PATH.stat().st_mtime>=FULL_RECORDS_PATH.stat().st_mtime

    if name=="chunking":
        from rag.config import RAG_CHUNKS_PATH,RAG_READY_RECORDS_PATH

        data=load(RAG_CHUNKS_PATH)
        return isinstance(data,dict) and bool(data.get("chunks")) and RAG_CHUNKS_PATH.stat().st_mtime>=RAG_READY_RECORDS_PATH.stat().st_mtime

    if name=="embedding":
        from rag.config import RAG_CHUNKS_PATH,RAG_EMBEDDING_CONFIG_PATH,RAG_EMBEDDINGS_PATH,RAG_FAISS_INDEX_PATH,RAG_VECTOR_METADATA_PATH

        if not all(path.exists() for path in (RAG_FAISS_INDEX_PATH,RAG_EMBEDDINGS_PATH,RAG_VECTOR_METADATA_PATH,RAG_EMBEDDING_CONFIG_PATH,RAG_CHUNKS_PATH)):
            return False

        config=load(RAG_EMBEDDING_CONFIG_PATH)
        metadata=load(RAG_VECTOR_METADATA_PATH)
        digest=hashlib.sha256(RAG_CHUNKS_PATH.read_bytes()).hexdigest()
        return isinstance(config,dict) and isinstance(metadata,list) and bool(metadata) and config.get("chunks_sha256")==digest and config.get("chunk_count")==len(metadata)

    return False


# ========== STAGE RUNNER ==========

def run_stage(title:str,name:str,action:Callable[[],Any],force:bool=False)->None:
    print_section(title)

    if not force and stage_done(name):
        print_status("SKIPPED","checkpoint valid")
        return

    try:
        action()
        print_status("SUCCESS")
    except Exception as exc:
        print_status("FAILED",f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise


# ========== STAGE OUTPUT RESET ==========

STAGE_ORDER=("discovery","classification","download","filter","chunking","embedding")


def clear_outputs_from(stage:str)->None:
    from literature_mining.config import CLASSIFIED_PAPERS_PATH,FULL_RECORDS_PATH,PAPERS_PATH
    from rag.config import RAG_CHUNKS_PATH,RAG_EMBEDDING_CONFIG_PATH,RAG_EMBEDDINGS_PATH,RAG_FAISS_INDEX_PATH,RAG_READY_RECORDS_PATH,RAG_VECTOR_METADATA_PATH

    outputs={
        "discovery":(PAPERS_PATH,CLASSIFIED_PAPERS_PATH,FULL_RECORDS_PATH,RAG_READY_RECORDS_PATH,RAG_CHUNKS_PATH,RAG_FAISS_INDEX_PATH,RAG_EMBEDDINGS_PATH,RAG_VECTOR_METADATA_PATH,RAG_EMBEDDING_CONFIG_PATH),
        "classification":(CLASSIFIED_PAPERS_PATH,FULL_RECORDS_PATH,RAG_READY_RECORDS_PATH,RAG_CHUNKS_PATH,RAG_FAISS_INDEX_PATH,RAG_EMBEDDINGS_PATH,RAG_VECTOR_METADATA_PATH,RAG_EMBEDDING_CONFIG_PATH),
        "download":(FULL_RECORDS_PATH,RAG_READY_RECORDS_PATH,RAG_CHUNKS_PATH,RAG_FAISS_INDEX_PATH,RAG_EMBEDDINGS_PATH,RAG_VECTOR_METADATA_PATH,RAG_EMBEDDING_CONFIG_PATH),
        "filter":(RAG_READY_RECORDS_PATH,RAG_CHUNKS_PATH,RAG_FAISS_INDEX_PATH,RAG_EMBEDDINGS_PATH,RAG_VECTOR_METADATA_PATH,RAG_EMBEDDING_CONFIG_PATH),
        "chunking":(RAG_CHUNKS_PATH,RAG_FAISS_INDEX_PATH,RAG_EMBEDDINGS_PATH,RAG_VECTOR_METADATA_PATH,RAG_EMBEDDING_CONFIG_PATH),
        "embedding":(RAG_FAISS_INDEX_PATH,RAG_EMBEDDINGS_PATH,RAG_VECTOR_METADATA_PATH,RAG_EMBEDDING_CONFIG_PATH),
    }

    print_section(f"RESET OUTPUTS FROM {stage.upper()}")
    removed=0
    for raw_path in outputs[stage]:
        path=Path(raw_path)
        if path.exists():
            path.unlink()
            removed+=1
            print(f"Removed   : {path}")
    if not removed:
        print("No generated output files to remove.")


# ========== RAG METADATA FILTER ==========

def _choose_filter_values(label:str,values:list[str])->list[str]:
    """Choose zero, one or multiple available metadata values."""
    if not values:
        return []

    print(f"\n{label}")
    print("  0. All")
    for index,value in enumerate(values,1):
        print(f"  {index}. {value}")

    while True:
        raw=input("Choose number(s), separated by commas [0]: ").strip()
        if not raw or raw=="0":
            return []

        selected=[]
        try:
            for token in raw.split(","):
                index=int(token.strip())
                if index<1 or index>len(values):
                    raise ValueError
                value=values[index-1]
                if value not in selected:
                    selected.append(value)
            return selected
        except ValueError:
            print("Invalid choice. Try again.")


def _choose_filter_year(label:str,minimum:int,maximum:int)->int|None:
    """Choose one optional year within the available range."""
    while True:
        raw=input(f"{label} [{minimum}-{maximum}, Enter=All]: ").strip()
        if not raw:
            return None
        if raw.isdigit() and minimum<=int(raw)<=maximum:
            return int(raw)
        print("Invalid year. Try again.")


def configure_rag_metadata_filter()->None:
    """Configure the in-memory metadata filter for the current chat session."""
    from rag.config import RAG_METADATA_FILTER,RAG_VECTOR_METADATA_PATH

    defaults={
        "category":[],
        "year_from":None,
        "year_to":None,
        "journal":[],
        "publisher":[],
        "context_type":[],
        "fulltext_format":[],
        "section":[],
        "include_dois":[],
        "exclude_dois":[],
    }
    RAG_METADATA_FILTER.clear()
    RAG_METADATA_FILTER.update(defaults)

    use_filter=input("Use metadata filter? [y/N]: ").strip().lower()
    if use_filter not in {"y","yes"}:
        print("Metadata filter     : All chunks")
        return

    if not RAG_VECTOR_METADATA_PATH.exists():
        raise FileNotFoundError(f"Vector metadata file not found: {RAG_VECTOR_METADATA_PATH}")

    with RAG_VECTOR_METADATA_PATH.open("r",encoding="utf-8") as file:
        records=json.load(file)
    if not isinstance(records,list) or not records:
        raise ValueError("vector_metadata.json must contain a non-empty list.")

    metadata_records=[record.get("metadata") or {} for record in records if isinstance(record,dict)]

    def available(key:str)->list[str]:
        return sorted(
            {
                str(metadata.get(key)).strip()
                for metadata in metadata_records
                if str(metadata.get(key) or "").strip()
            },
            key=str.casefold,
        )

    years=sorted(
        {
            int(metadata["year"])
            for metadata in metadata_records
            if str(metadata.get("year") or "").isdigit()
        }
    )

    category_filter=_choose_filter_values("Category",available("category"))
    year_from=year_to=None
    if years:
        while True:
            year_from=_choose_filter_year("From year",years[0],years[-1])
            year_to=_choose_filter_year("To year",years[0],years[-1])
            if year_from is None or year_to is None or year_from<=year_to:
                break
            print("From year must not be greater than to year.")

    publisher_filter=_choose_filter_values("Publisher",available("publisher"))
    journal_filter=_choose_filter_values("Journal",available("journal"))
    context_filter=_choose_filter_values("Context type",available("context_type"))
    format_filter=_choose_filter_values("Full-text format",available("fulltext_format"))

    RAG_METADATA_FILTER.update({
        "category":category_filter,
        "year_from":year_from,
        "year_to":year_to,
        "journal":journal_filter,
        "publisher":publisher_filter,
        "context_type":context_filter,
        "fulltext_format":format_filter,
    })

    active={key:value for key,value in RAG_METADATA_FILTER.items() if value not in (None,[],{})}
    print("\nActive metadata filter")
    print("-"*OUTPUT_WIDTH)
    if not active:
        print("All chunks")
        return
    for key,value in active.items():
        print(f"{key:<16}: {value}")


# ========== RAG CHAT SESSION ==========

def run_chat_session()->None:
    """Run one continuous RAG chat session until END SESSION is entered."""
    llm_module=__import__(
        "rag.llm_ans_gen",
        fromlist=["answer_query","configure_llm_provider"],
    )
    answer_query=llm_module.answer_query
    configure_llm_provider=llm_module.configure_llm_provider

    if not configure_llm_provider():
        print_status("FAILED","No LLM API selected")
        return

    print(
        "Type CHANGE FILTER to reconfigure metadata, CHANGE LLM to switch API "
        "or END SESSION to close."
    )

    while True:
        try:
            query=input("\nQuestion: ").strip()
        except (EOFError,KeyboardInterrupt):
            print("\n\nRAG CHAT ENDED")
            print("="*OUTPUT_WIDTH)
            return

        if query=="CHANGE FILTER":
            print_section("RAG METADATA FILTER")
            configure_rag_metadata_filter()
            continue
        if query=="CHANGE LLM":
            print_section("LLM API")
            configure_llm_provider()
            continue
        if query=="END SESSION":
            print("\nRAG CHAT ENDED")
            print("="*OUTPUT_WIDTH)
            return
        if not query:
            continue

        try:
            result=answer_query(query)
            print("\nANSWER")
            print("="*OUTPUT_WIDTH)
            print(result["answer"])
            print("\nSOURCES")
            print("="*OUTPUT_WIDTH)

            sources=result.get("sources") or []
            if not sources:
                print("No sources.")
            else:
                for source in sources:
                    print(
                        f"[{source['source_number']}] {source['title']}\n"
                        f"    Section : {source['section']}\n"
                        f"    DOI     : {source['doi']}"
                    )

            print("\nOUTPUT")
            print("="*OUTPUT_WIDTH)
            print(result["output_file"])
        except Exception as exc:
            print_status("CHAT ERROR",f"{type(exc).__name__}: {exc}")


# ========== MAIN PIPELINE ==========

def main(argv:list[str]|None=None)->None:
    parser=argparse.ArgumentParser(description="Run the pipeline from a selected stage through the end.")
    parser.add_argument("-force","--force",action="store_true",help="Clear generated outputs and rebuild the selected stages.")
    parser.add_argument("--no-chat",action="store_true",help="Finish after building the vector store.")

    mode_group=parser.add_mutually_exclusive_group()
    mode_group.add_argument("--literature-only",action="store_true",help="Run discovery, classification and download only.")
    mode_group.add_argument("--rag-only",action="store_true",help="Start from RAG filter and run through embedding and chat.")
    mode_group.add_argument("--classification-only",action="store_true",help="Start from classification and run through the end.")
    mode_group.add_argument("--download-only",action="store_true",help="Start from download and run through the end.")
    mode_group.add_argument("--filter-only",action="store_true",help="Start from RAG filter and run through the end.")
    mode_group.add_argument("--chunking-only",action="store_true",help="Start from chunking and run through the end.")
    mode_group.add_argument("--embedding-only",action="store_true",help="Start from embedding and run through chat.")
    args=parser.parse_args(argv)

    if args.embedding_only:
        start_stage="embedding"
    elif args.chunking_only:
        start_stage="chunking"
    elif args.filter_only or args.rag_only:
        start_stage="filter"
    elif args.download_only:
        start_stage="download"
    elif args.classification_only:
        start_stage="classification"
    else:
        start_stage="discovery"

    explicit_mode=any((args.literature_only,args.rag_only,args.classification_only,args.download_only,args.filter_only,args.chunking_only,args.embedding_only))
    end_stage="download" if args.literature_only else "embedding"
    start_index=STAGE_ORDER.index(start_stage)
    end_index=STAGE_ORDER.index(end_stage)
    selected_stages=STAGE_ORDER[start_index:end_index+1]
    force_selected=args.force

    mode=(
        "Literature only" if args.literature_only else
        f"Start from {start_stage}" if explicit_mode else
        "Full pipeline"
    )

    TERMINAL_LOG_PATH.parent.mkdir(parents=True,exist_ok=True)
    original_stdout,original_stderr=sys.stdout,sys.stderr

    with TERMINAL_LOG_PATH.open("a",encoding="utf-8") as log_file:
        stdout_tee=Tee(original_stdout,log_file)
        stderr_tee=Tee(original_stderr,log_file)
        sys.stdout,sys.stderr=stdout_tee,stderr_tee

        try:
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                stream=sys.stdout,
                force=True,
            )

            print_section("LLM-RAG PIPELINE")
            print(f"Run start : {datetime.now().isoformat(timespec='seconds')}")
            print(f"Mode      : {mode}")
            print(f"Stages    : {' -> '.join(selected_stages)}")
            print(f"Log file  : {TERMINAL_LOG_PATH}")

            if force_selected:
                clear_outputs_from(start_stage)

            if "discovery" in selected_stages:
                run_stage(
                    "OPENALEX DISCOVERY",
                    "discovery",
                    lambda:runpy.run_module("literature_mining.api_openalex",run_name="__main__"),
                    force_selected,
                )

            if "classification" in selected_stages:
                run_stage(
                    "CLASSIFICATION",
                    "classification",
                    lambda:runpy.run_module("literature_mining.corpus_builder",run_name="__main__"),
                    force_selected,
                )

            if "download" in selected_stages:
                from literature_mining.config import CLASSIFIED_PAPERS_PATH,FULL_RECORDS_PATH

                run_stage(
                    "DOWNLOAD / PARSE / ASSETS",
                    "download",
                    lambda:__import__("literature_mining.pipeline",fromlist=["build_fulltext_corpus"]).build_fulltext_corpus(CLASSIFIED_PAPERS_PATH,FULL_RECORDS_PATH),
                    force_selected,
                )

            if "filter" in selected_stages:
                run_stage("RAG FILTER","filter",lambda:runpy.run_module("rag.filter",run_name="__main__"),force_selected)

            if "chunking" in selected_stages:
                run_stage("CHUNKING","chunking",lambda:runpy.run_module("rag.chunking",run_name="__main__"),force_selected)

            if "embedding" in selected_stages:
                run_stage("EMBEDDING","embedding",lambda:runpy.run_module("rag.embedding",run_name="__main__"),force_selected)
                if not args.no_chat:
                    print_section("RAG METADATA FILTER")
                    configure_rag_metadata_filter()
                    print_section("RAG CHAT")
                    run_chat_session()

            print_section("PIPELINE COMPLETE")
            print_status("SUCCESS")
            print(f"Run end   : {datetime.now().isoformat(timespec='seconds')}")
            print(f"Log file  : {TERMINAL_LOG_PATH}")
        except Exception:
            print_section("PIPELINE FAILED")
            print_status("FAILED")
            print(f"Run end   : {datetime.now().isoformat(timespec='seconds')}")
            print(f"Log file  : {TERMINAL_LOG_PATH}")
            raise
        finally:
            logging.shutdown()
            stdout_tee.finish()
            stderr_tee.finish()
            sys.stdout,sys.stderr=original_stdout,original_stderr


if __name__=="__main__":
    main()