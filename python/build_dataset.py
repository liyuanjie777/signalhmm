import glob
import os
from pathlib import Path
import numpy as np
import pod5
import pysam
from fastmap.fileio import ReadsFile, Read
from fastmap.signal import mv2mvidx
from fastmap.sequence import sequence_kmer_id
import csv

def extract_data_with_gold_path(fn_bams, fn_pod5s, fn_out, min_length):
    file_out = ReadsFile()
    file_out.writer(fn_out)
    for i, fn_bam in enumerate(fn_bams):
        count = 0
        fn_bam = glob.glob(fn_bam)[0]
        fn_pod5 = glob.glob(fn_pod5s[i])[0]
        with pod5.DatasetReader(fn_pod5) as pod5_file:
            bam = pysam.AlignmentFile(fn_bam, "rb", check_sq=False)
            print(f"converting {fn_bam}")
            for read in bam.fetch(until_eof=True):
                if not read.query_sequence or read.is_unmapped:
                    continue
                readp5 = pod5_file.get_read(read.query_name)
                if not readp5:
                    continue
                mv = read.get_tag("mv")
                ts= read.get_tag("ts")
                signal = readp5.signal_pa[ts:]
                if len(signal) < min_length:
                    continue
                if np.sum(mv[1:]) != len(read.query_sequence):
                    continue
                seq = read.get_forward_sequence().upper()[::-1]
                kmer_idx = sequence_kmer_id(seq, 9, "AAAAAA", "AA") 
                mv = mv2mvidx(mv, signal.size)
                mv = kmer_idx[mv]
                read_data = Read(read.query_name, read.reference_name, signal.tolist(), mv.tolist())
                file_out.append(read_data)
                count += 1
                if count >= 200000:
                    break
        print(f"write {count} read from {fn_bam}")

fn_bams = ["/home/yuanjie/Projects/4sU_nanopore/utp_hiPSC-CM_ivt.bam"]
fn_pod5s = ["/home/yuanjie/Projects/rawencode"]
fn_out = "./test.bin"
extract_data_with_gold_path(fn_bams, fn_pod5s, fn_out, 1000)