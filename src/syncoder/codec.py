import logging
import typing
import json
from typing import Optional,Union, Callable, Tuple, Literal, cast  #requires python 3.8 or later
from warnings import deprecated

import numpy as np
from numpy.typing import ArrayLike
import galois

from . import sector01
from .CodecHelpers import *

#### ROADMAP ####
# - Strand prefix sub-encoder.
# - Sample objective functions (at least minimize homopolymers and avoid annealing.)

lipsum = b"Lorem ipsum dolor sit amet, consectetuer adipiscing elit. Aenean commodo ligula eget dolor. Aenean massa. Cum sociis natoque penatibus et magnis dis parturient montes, nascetur ridiculus mus. Donec quam felis, ultricies nec, pellentesque eu, pretium quis, sem. Nulla consequat massa quis enim. Donec pede justo, fringilla vel, aliquet nec, vulputate eget, arcu. In enim justo, rhoncus ut, imperdiet a, venenatis vitae, justo. Nullam dictum felis eu pede mollis pretium. Integer tincidunt. Cras dapibus. Vivamus elementum semper nisi. Aenean vulputate eleifend tellus. Aenean leo ligula, porttitor eu, consequat vitae, eleifend ac, enim. Aliquam lorem ante, dapibus in, viverra quis, feugiat a, tellus. Phasellus viverra nulla ut metus varius laoreet. Quisque rutrum. Aenean imperdiet. Etiam ultricies nisi vel augue. Curabitur ullamcorper ultricies nisi. Nam eget dui. Etiam rhoncus. Maecenas tempus, tellus eget condimentum rhoncus, sem quam semper libero, sit amet adipiscing sem neque sed ipsum." #cspell:disable-line
logger = logging.getLogger(__name__)


def compute_num_strands(nbytes:int, 
                 inner_alphabet_size:int=32, 
                 inner_d:int=5, 
                 inner_n:Optional[int]=None, 
                 n_redundant_strands:int=5)->int:
    """
    Computes the number of strands needed to encode a given number of bytes.

    Args:
        nbytes (int): The number of bytes to encode.
        inner_alphabet_size (int, optional): Size of the inner alphabet (must be a prime power). Defaults to 32.
        inner_d (int, optional): Inner codeword distance. Defaults to 5.
        inner_n (Optional[int], optional): Number of symbols in inner block (n < inner_alphabet_size). Defaults to inner_alphabet_size-1.
        n_redundant_strands (int, optional): Number of redundant strands. Defaults to 5.

    Returns:
        int: The minimum number of strands required to encode the given number of bytes.
    """
    #TODO: do some algebra to solve for n_strands.
    if inner_n is None:
        inner_n = inner_alphabet_size - 1
    
    k = inner_n - (inner_d - 1)
    bits_per_strand_max = np.ceil(np.log2(inner_alphabet_size))*k
    bits_per_strand_min = np.floor(np.log2(inner_alphabet_size))*k-16 #16 bits for largest possible index.
    #min_m=1
    min_m = int( np.floor(nbytes*8 / bits_per_strand_max + n_redundant_strands) )
    #max_m=2**16-1
    max_m = int( np.ceil(nbytes*8 / bits_per_strand_min + n_redundant_strands) )
    

    _t = logger.getEffectiveLevel()
    logger.setLevel(logging.ERROR) #suppress debug messages
    while min_m<max_m:
        mid = (min_m+max_m)//2
        codec = BaseNBlockCodec(inner_alphabet_size=inner_alphabet_size,
                                inner_d=inner_d,
                                inner_n=inner_n,
                                n_redundant_strands=n_redundant_strands,
                                n_strands=mid)
        if codec.block_capacity_bytes < nbytes:
            min_m = mid+1
        else:
            max_m = mid
    logger.setLevel(_t) #restore logger level
    return min_m

class BaseNBlockCodec:
    def __init__(self, 
                 inner_alphabet_size:int=32, 
                 inner_d:int=5, 
                 inner_n:Optional[int]=None, 
                 n_redundant_strands:int=5, 
                 n_strands:int=100,
                 max_strand_index:Optional[int]=None,
                 index_type:Literal["binary", "inner symbol", "inner"]="binary",
                 index_location:Literal["middle", "beginning", "end"]="middle",
                 outer_codec:Literal["galois","leopard"]="galois",
                 lazy_outer:bool = False):
        """  
        Initialize the Codec object.

        Args:
            inner_alphabet_size (int): Size of the inner alphabet (must be a prime power).
            inner_d (int): Inner codeword distance.
            inner_n (Optional[int]): Number of symbols in inner block (n < inner_alphabet_size). Default: inner_alphabet_size-1.
            n_redundant_strands (int): Number of redundant strands.
            n_strands (int): Number of "strands" stored by this codec including redundant strands.
            max_strand_index (Optional[int]): Maximum guaranteed index. Default: n_strands.
            index_type (str): Type of index to use. Options: "binary", "inner symbol", "inner". Default: "binary".
                index_type "binary" integrates the index into the data stream as a binary number.  
                    This may help packing efficiency.
                index_type "inner symbol"/"inner" integrates the index inner code symbol symbols.
                    This may help packing efficiency and always simplifies index extraction.
            index_location (str): Location of the index within the inner code. Options: "middle", "beginning", "end". Default: "middle".
                index_location "middle" (default) places the index after the data symbols but before the redundancy symbols.
                index_location "beginning" places the index before the data symbols.
                index_location "end" places the index after the redundancy symbols. (not implemented)
            outer_codec (str): Outer codec to use. Options: "galois", "leopard". Default: "galois".
                outer_codec ("galois") uses the galois library for the outer Reed Solomon code.
                outer_codec ("leopard") uses the FFT-based eeLeopard library for the outer Reed Solomon code.  
                            This is faster for large n_strands (up to 2^16) but not compatible with the galois implementation.
                            Not all combinations of n_strands and n_redundant_strands are supported.
                            Must satisfy: n_strands <= 2**16 - 2**ceil(log2(n_strands-n_redundant_strands))
            lazy_outer (bool): If True, the outer code will be initialized lazily. Default: False.
        """
        if n_strands<=255:
            self.outer_alphabet_size_bytes = 1
        else:
            self.outer_alphabet_size_bytes = 2 
        
        self.outer_codec_name = outer_codec
        del outer_codec # remove to avoid confusion with self.outer_coder
        if (self.outer_codec_name == "galois") and (n_strands > 2**(8*self.outer_alphabet_size_bytes)-1):
            raise ValueError("Too many strands for outer code.")
        if self.outer_codec_name == "leopard":
            if eeleopard_available is False:
                raise ValueError("eeLeopard library not available.  Please install eeLeopard to use leopard outer code.")
            if n_strands <= 2**16 - 2**np.ceil(np.log2(n_strands-n_redundant_strands)).astype(int):
                raise ValueError("n_strands and n_redundant_strands combination not supported by leopard outer code." + \
                                 "  Must satisfy: n_strands <= 2**16 - 2**ceil(log2(n_strands-n_redundant_strands))" + \
                                    f"  n_strands={n_strands}, n_redundant_strands={n_redundant_strands}" + \
                                    f"2**16 - 2**ceil(log2(n_strands-n_redundant_strands))={2**16 - 2**np.ceil(np.log2(n_strands-n_redundant_strands)).astype(int)}")
        self.n_strands = n_strands
        if max_strand_index is None:
            max_strand_index = n_strands
        if max_strand_index<n_strands:   
            raise ValueError("max_strand_index must be greater than or equal to n_strands.")
        self.max_strand_index = max_strand_index
        
        if index_type not in {"binary","inner symbol","inner"}:
            raise ValueError("index_type must be 'binary' or 'inner symbol'.")
        #"inner" and "inner symbol" are synomymous.
        self.index_type = "inner" if index_type == "inner symbol" else index_type

        if index_location in {"middle","beginning","end"}:
            self.index_location = index_location
            if index_location == "end":
                raise NotImplementedError("index_location 'end' is not implemented.")
            if index_location != "middle" and index_type == "binary":
                raise ValueError("index_location 'beginning' or 'end' not supported for index_type 'binary'.")
        else:
            raise ValueError("index_location must be 'middle', 'beginning', or 'end'.")

        self.n_message_strands = n_strands - n_redundant_strands

        if inner_n is None:
            inner_n = inner_alphabet_size - 1
        else:
            #TODO: if inner_n is requested to be too large, double up on inner blocks for a single "strand"
            #      make sure extra sequence numbers are not added to inner blocks.  and or maybe add a 
            #      parameter for the number of inner blocks per strand.
            assert inner_n<inner_alphabet_size
        self.inner_n = inner_n
        
        if inner_alphabet_size in {32, 128, 256}:
            try:
                import fastrs
                self.inner_coder = fastrs.ReedSolomon(n=inner_alphabet_size-1,d=inner_d,field=fastrs.GF(inner_alphabet_size))
            except ImportError:
                logger.warning("fastrs library not available.  Falling back to galois library for inner code.")
                self.inner_coder = galois.ReedSolomon(n=inner_alphabet_size-1,d=inner_d,field=galois.GF(inner_alphabet_size))
        else:
            self.inner_coder = galois.ReedSolomon(n=inner_alphabet_size-1,d=inner_d,field=galois.GF(inner_alphabet_size))
        #  in units of symbols (there are q=inner_alphabet_size possible symbols)
        #  ##################strand (n symbols)#######################
        #  # message                         # index #   redundancy  #
        #  |<----------------- k ------------------->|<---- d-1 ---->|
        #  |<-----------------------  n ---------------------------->|
        #
        #  sizes in bytes:
        #  |<---- self.data_chunk_size ----->|<- . ->|
        #                                        ^ = self.index_bits <-- in bits not bytes.
        #  note: actual k remains alphabet_size-1, but the code is shortened (0 padded) to inner_n symbols. 
        k = inner_n - (inner_d - 1) 
        self.inner_k = k
        q = self.inner_coder.field.order


        #message length in bytes (without index)
        if self.index_type == "binary":
            #number of bytes needed to store the index
            self.index_bits = np.ceil(np.log2(max_strand_index)).astype(int)
            logger.debug("bits per strand used for indexing: {}".format(self.index_bits))
            self.data_chunk_size = int(k*np.log2(q)-self.index_bits) // 8
        elif self.index_type == "inner":
            self.index_symbols = len(_int_to_baseN(max_strand_index,q))
            self.data_symbols = k-self.index_symbols
            self.data_chunk_size = int(self.data_symbols*np.log2(q)) // 8
            assert k == self.data_symbols + self.index_symbols
            logger.debug("data chunk size in symbols: {}".format(self.data_symbols))
            logger.debug(f"number of inner symbols: {k}; index symbols: {self.index_symbols}")

        logger.debug( "strand capacity in bytes: {}".format(self.data_chunk_size) )
        #todo: only execute if logging level is debug or warning
        if logger.isEnabledFor(logging.DEBUG) or logger.isEnabledFor(logging.WARNING):
            self.__compute_waste()

        self.block_capacity_bytes = self.data_chunk_size*(self.n_strands - n_redundant_strands) 
        logger.debug( "codec message size: {} bytes".format(self.block_capacity_bytes) )

        #init the outer coder 
        if self.outer_alphabet_size_bytes==2 and self.data_chunk_size%2!=0:
            raise ValueError("data_chunk_size must be even for 16 bit outer code.")
        #c=0 to match reedsolo library's default for code compatibility with prior versions of this codec.
        #   This may be changed in a future major version.

        self.outer_d = n_redundant_strands+1
        if self.outer_codec_name == "leopard":
            self.outer_coder = WrappedLeopard(n=self.n_strands,
                                              k=self.n_strands-n_redundant_strands,
                                              m=8*self.outer_alphabet_size_bytes)
        elif self.outer_codec_name == "galois":
            self.outer_field = galois.GF(2**(self.outer_alphabet_size_bytes*8))
            if lazy_outer:
                self.outer_coder = None
            else:
                self.outer_coder = galois.ReedSolomon(n=2**(self.outer_alphabet_size_bytes*8)-1,
                                                      d=self.outer_d,
                                                      c=0,
                                                      field=self.outer_field)

    def __compute_waste(self):
        k = self.inner_k
        q = self.inner_coder.field.order
        if self.index_type == "binary":
            _wasted_bits = k*np.log2(q) - (self.data_chunk_size*8+self.index_bits )
            logger.debug( "{} bits wasted per strand".format( _wasted_bits ) )
            logger.debug( "Maximum strand index (using wasted bits): {}".format(2**(int(self.index_bits+_wasted_bits))))
            _wasted_symbols = _wasted_bits/np.log2(q)
        elif self.index_type == "inner":
            data_chunk_symbols_used = self.data_chunk_size*8/np.log2(q)  
            _wasted_symbols = self.data_symbols - data_chunk_symbols_used
            logger.debug( f"Maximum strand index:{q**self.index_symbols}")
        else:
            raise ValueError("Unknown index type: {}".format(self.index_type)) #should be impossible to get here.
        if  _wasted_symbols>=1:
            logger.warning( "{} symbols wasted per strand.  Consider decreasing inner_n.".format( _wasted_symbols) )
        else:
            logger.debug("{} symbols wasted per strand".format( _wasted_symbols))

    def generate_sector1(self, alphabets,vendor_id = "UNKNOWN", primer_len=40, file_meta_data=None):
        #change to lazy imports when python 3.15 is common.
        #these don't take particularly long to import but i don't want to bloat things more.
        import sys
        import uuid
        import json
        from collections import OrderedDict

        alen = len(alphabets[0])
        abases = len(alphabets[0][0])

        for a in alphabets:
            if len(a) != alen:
                raise ValueError("All alphabets must be of the same length")
            for s in a:
                if len(s) != abases:
                    raise ValueError("All elements of alphabets must be the same number of bases")
        
        files_nstrands = 0
        if file_meta_data is not None:
            for block_name, block_meta in file_meta_data.items():
                strand_count_code_block = block_meta["blen"]//self.data_chunk_size+self.outer_d-1
                strand_count = strand_count_code_block*len(block_meta["istart"])
                files_nstrands+=strand_count
        
        #encode as one string to save space.
        alphabets = [" ".join(x) for x in alphabets]

        sector1 = OrderedDict(sector01.get_sector_1_obj())
        #reserve octets 4-5 for the number of strands in sector 1.
        u = bytearray(uuid.uuid4().bytes)
        u[6] = 8<<4
        u[8] = (u[8] & 0b00111111) | 0b10000000
        u[4] = 0
        u[5] = 0        
        sector1["id"] = str(uuid.UUID(bytes=bytes(u) ))
        sector1["codec"]["ver"] = sys.modules['.'.join(__name__.split('.')[:-1])].__version__
        codec_params = sector1["codec"]["params"]
        codec_params["alphs"] = alphabets
        codec_params["innerd"] = self.inner_coder.d
        codec_params["innern"] = self.inner_n
        codec_params["nstrands"] = self.n_strands
        codec_params["neccstrand"] = self.outer_d-1
        codec_params["imax"] = self.max_strand_index
        codec_params["itype"] = self.index_type
        codec_params["ilocation"] = self.index_location
        sector1["vendorid"] = vendor_id
        seq_params = sector1["seq"]
        osize = self.inner_n*abases+primer_len
        seq_params["osizemin"] = osize
        seq_params["osizemedian"] = osize
        seq_params["osizemax"] = osize
        seq_params["ocount"] = files_nstrands
        #these two don't make sense
        seq_params["orepmin"] = 1
        seq_params["orepmax"] = 100

        if file_meta_data is not None:
            sector1["addl"] = {"fmeta": file_meta_data}

        sector1.move_to_end("id",last=False) #guarentee this is in the first code block.
        #add this in when file meta is present.
        #s1_len = len(json.dumps(sector1,separators=(',', ':')).encode('utf-8'))
        #s1_strands = s1_len//self.data_chunk_size + (1 if s1_len%self.data_chunk_size>0 else 0)
        #s1_redundant_strands = 50*(s1_len//self.block_capacity_bytes + (1 if s1_len%self.block_capacity_bytes>0 else 0))
        #s1_strands += s1_redundant_strands

        #sector1["id"] = uid+f":{s1_strands:05d}"

        return sector1

    def encode(self,data:bytes,index_start:int=0)->list[list[int]]:
        """ Encodes the given data using the outer and inner codes.

        Args:
            data (bytes): The input data to be encoded.
            index_start (int, optional): The starting index for the encoded chunks. Defaults to 0.

        Returns:
            list[list[int]]: The encoded chunks of data.
        """


        #encode process outline:
        #  0. serial data 
        #  |--------------------------------... -----------|
        #  1. strand length payload chunks (self.data_chunk_size in bytes)
        #  |<----------------- self.data_chunk_size ------------->|
        #  |<----------------- self.data_chunk_size ------------->|
        #  ...
        #  |<----------------- self.data_chunk_size ------------->|
        #  2. outer code  (r= outer code redundancy applied to columns)
        #  |<----------------- self.data_chunk_size ------------->|
        #  |<----------------- self.data_chunk_size ------------->|
        #  ...
        #  |<----------------- self.data_chunk_size ------------->|
        #  |<rrrrrrrrrrrrrrrrr self.data_chunk_size rrrrrrrrrrrrr>|
        #  ...
        #  |<rrrrrrrrrrrrrrrrr self.data_chunk_size rrrrrrrrrrrrr>|
        #  3. inner code  (R= inner code redundancy applied to rows)
        #                 (* = inner code symbol)
        #                 (@= binary index concatenated to data bits)
        #                 (a= binary index concatenated to outer code redundancy bits)
        #     When index type is inner code, @ and a are full symbols.
        #  |<***************** self.data_chunk_size *************@@@RRRRRRRR>|
        #  |<***************** self.data_chunk_size *************@@@RRRRRRRR>|
        #  ...
        #  |<***************** self.data_chunk_size *************@@@RRRRRRRR>|
        #  |<rrrrrrrrrrrrrrrrr self.data_chunk_size rrrrrrrrrrrrraaaRRRRRRRR>|
        #  ...
        #  |<rrrrrrrrrrrrrrrrr self.data_chunk_size rrrrrrrrrrrrraaaRRRRRRRR>|

        #lazy init outer code
        if self.outer_coder is None:
            self.outer_coder = galois.ReedSolomon(n=2**(self.outer_alphabet_size_bytes*8)-1,
                                                        d=self.outer_d,
                                                        c=0,
                                                        field=self.outer_field)

        #1. Reshape data 
        logger.debug("applying outer code to {} bytes".format(len(data)))
        # reshape data so columns can be coded independently.
        if self.outer_alphabet_size_bytes==1:
            data_np = np.frombuffer(data,dtype=np.uint8)
            assert len(data_np)%self.data_chunk_size == 0
            data_np = data_np.reshape(-1,self.data_chunk_size)
        elif self.outer_alphabet_size_bytes==2:
            data_np = np.frombuffer(data,dtype=np.uint16)
            if self.data_chunk_size%2!=0:
                raise ValueError("data_chunk_size must be even for 16 bit outer code.")
            if len(data_np)%(self.data_chunk_size//2) != 0:
                raise ValueError(f"data length(={len(data_np)}) must be multiple of data_chunk_size//2(={self.data_chunk_size//2})."+
                                  " Consider padding data.") 
            data_np = data_np.reshape(-1,self.data_chunk_size//2)
        else:
            raise ValueError("Unsupported outer code byte size.")

        #2. apply the outer code (encode columns of data)
        data_enc_cols = np.array([self.outer_coder.encode(dc) for dc in data_np.transpose()],dtype=data_np.dtype)

        data_enc_chunks = data_enc_cols.transpose()
        
        logger.debug("outer coded strands: {}".format(data_enc_chunks.shape[0]))

        #3. apply the inner code
        chunks = []
        index = index_start
        _temp = 0
        for chunk in data_enc_chunks:
            #add index to "strand".
            d = chunk.tobytes()
            #use little endian to match x86/x64 byte order and avoid needing to pad byte string.
            chunk = int.from_bytes(d,'little') 
            if self.index_type == "binary":
                #add index to end (MS bits)
                chunk += index<<(self.data_chunk_size*8)

                #but.. we still need to pad out the symbol stream.
                chunk = _int_to_baseN(chunk,self.inner_coder.field.order,length=self.inner_k)
            elif self.index_type == "inner":
                chunk = _int_to_baseN(chunk,self.inner_coder.field.order,length=self.data_symbols)
                index_symbols = _int_to_baseN(index,self.inner_coder.field.order,length=self.index_symbols)
                if self.index_location == "middle":
                    chunk += index_symbols
                elif self.index_location == "beginning":
                    chunk = index_symbols + chunk
                else:
                    raise NotImplementedError("index_location 'end' is not implemented.")

            index += 1
            chunks.append(chunk)

        #apply inner code
        ic_chunks= [self.inner_coder.encode(c).tolist() for c in chunks] 

        return ic_chunks

    def decode(self, data: list[list[int]], index_start: int = 0, n_strands: int|None = None) -> Tuple[bytes|None,ArrayLike,ArrayLike,ArrayLike]:
        """
        Decodes the given data.

        Args:
            data (list[list[int]]): The encoded data to be decoded.
            index_start (int, optional): The starting index for decoding. Defaults to 0.
            n_strands (int, optional): The number of strands expected. Defaults to n_strands set in constructor.

        Returns:
            bytes|None: The decoded data. Or None if decoding failed.
            outer erasures: list of erasures in outer code.
            outer errors: list of errors in outer code.
            inner errors: list of number of errors in inner code by strand index. -1 -> strand not present.

        Raises:
            None
        """

        #lazy init outer code
        if self.outer_coder is None:
            self.outer_coder = galois.ReedSolomon(n=2**(self.outer_alphabet_size_bytes*8)-1,
                                                        d=self.outer_d,
                                                        c=0,
                                                        field=self.outer_field)

        if n_strands is None:
            n_strands = self.n_strands

        # inner decode
        ## TODO: handle erasures in inner code.

        # I'm sure it'll be a (FieldArray,int) ----------------V
        #chunked_data:list[Tuple[galois.FieldArray,int]] = [self.inner_coder.decode(d,errors=True) for d in data if d != []] #type:ignore
        chunked_data = self.inner_coder.decode(data,errors=True)  #type:ignore
        chunked_data:list[Tuple[galois.FieldArray,int]] = zip(chunked_data[0],chunked_data[1]) 

        # handle outer decode
        ordered_chunks:list[bytes|None] = [None] * n_strands
        chunk_errors:list[int] = [-1] * n_strands
        for chunk in chunked_data:
            #TODO: decide if its better to throw these out or keep them.
            #if chunk[1]<0: #can't decode and the address may be bad so discard.
            #    continue
            if self.index_type == "binary":
                chunk_int = _baseN_to_int(chunk[0].tolist(), self.inner_coder.field.order)
                chunk_index = (chunk_int >> (self.data_chunk_size * 8)) - index_start
                _mask = (2 ** (self.data_chunk_size * 8)) - 1
                chunk_int = chunk_int & _mask
            elif self.index_type == "inner":
                if self.index_location == "middle":
                    chunk_int = _baseN_to_int(chunk[0][:self.data_symbols].tolist(),self.inner_coder.field.order)
                    chunk_index = _baseN_to_int(chunk[0][self.data_symbols:].tolist(),self.inner_coder.field.order) - index_start
                elif self.index_location == "beginning":
                    chunk_index = _baseN_to_int(chunk[0][:-self.data_symbols].tolist(),self.inner_coder.field.order) - index_start
                    chunk_int = _baseN_to_int(chunk[0][-self.data_symbols:].tolist(),self.inner_coder.field.order)
                else:
                    raise NotImplementedError("index_location 'end' is not implemented.")
            else:
                raise ValueError("Unknown index type: {}".format(self.index_type)) #should be impossible to get here.
            #this can be to big sometimes.  TODO handle more gracefully
            try:
                chunk_bytes:bytes = chunk_int.to_bytes(self.data_chunk_size, 'little')
                try:
                    ordered_chunks[chunk_index] = chunk_bytes
                    chunk_errors[chunk_index] = chunk[1]
                except IndexError:
                    logger.info("strand index out of bounds:" + str(chunk_index))
            except OverflowError:
                logger.info("chunk overflow for strand index:" + str(chunk_index)+ "intval: "+ str(chunk_int))

        # identify erasures
        erasures = []
        for i, c in enumerate(ordered_chunks):
            if c is None:
                erasures.append(i)  # remember where erasure is
                ordered_chunks[i] = b'\x00' * self.data_chunk_size  # fill in erasures with zeros
        #we're all bytes now, but the checker can't tell that.
        ordered_chunks_bytes:list[bytes] = typing.cast(list[bytes],ordered_chunks)

        # report erasures (lost strands) in outer code
        logger.info("erasures (lost) chunks: {}".format(erasures))

        if self.outer_alphabet_size_bytes==1:
            outer_dtype = np.uint8
        elif self.outer_alphabet_size_bytes==2:
            outer_dtype = np.uint16
        else:
            raise ValueError("Unsupported outer code byte size.")
        data_np_encoded = np.array([np.frombuffer(c, dtype=outer_dtype) for c in ordered_chunks_bytes]).transpose() 

        has_erasuers = len(erasures)>0
        erasures_bool = np.zeros(data_np_encoded.shape[1],dtype=bool)
        if has_erasuers:
            erasures_bool[erasures] = True
        data_decoded_results = [self.outer_coder.decode(dc,erasures=erasures_bool,errors=True) for dc in data_np_encoded]
        data_errata_col_pos = [] #galois doesn't report error positions
        data_num_errors = [int(x[1]) for x in data_decoded_results]
        if -1 in data_num_errors:
            logger.error("Outer code decode failed on at least one column.")
            return None, erasures, data_num_errors, chunk_errors
            #raise ValueError(f"Fast mode outer code decode failed on at least one column.  numerrors:{data_num_errors}")
        logger.info("Found {} outer code column errors.".format(data_num_errors))
        data_decoded_chunks = np.array([np.array(d[0]) for d in data_decoded_results],dtype=outer_dtype).transpose()

        data_decoded = data_decoded_chunks.flatten().tobytes()

        errors = []
        for i, pos in enumerate(data_errata_col_pos):
            for strand in pos:
                if (not(strand in erasures)):
                    errors.append((strand, i))
        errors.sort(key=lambda x: x[0])

        # unlikely to find an error since it would have to pass the inner code.
        for e in errors:
            if e[0] in erasures:
                pass
            else:
                logger.info("Outer code errors found on strand {}, byte {}.".format(*e))

        return data_decoded, erasures, data_num_errors, chunk_errors # pyright: ignore[reportPossiblyUnboundVariable] 

    
    @_check_deprecated
    def extract_index_dna(self, dna: str|bytes, alphabet:list[str], alternate_alphabet:list[str], error_check: bool|Literal["erasures"] = False, padding: Literal["left","right"]="right") -> int:
        """
        Extracts the index from the given DNA strand.

        Args:
            dna (str|bytes): The input DNA strand from which to extract the index.
            error_check (bool|Literal["erasures"], optional): If True, the inner_codec will be used to 
                attempt to check for errors.  if "erasures", the inner codec will check only if it encounters an N.
                Defaults to False.
            padding Literal["left","right"], optional): Assume any missing bases are left or right of index.  
                Defaults to "right".
                Note: padded sequences are unlikely to error correct properly.
            alphabet (list[str]): The primary set of symbols used, in order, for encoding.
            alternate_alphabet (list[str]): The alternate (aka synonymous) set of symbols used, in order, for encoding.

        Returns:
            int: The index. or -1 if error_check==True and unrecoverable error found.
        """
        symbol_len:int = len(alphabet[0])
        if isinstance(dna,bytes):
            dna= dna.decode()
        dna_s:str = cast(str,dna)

        num_missing = self.inner_k*symbol_len - len(dna_s) # in DNA bases
        if num_missing>0: #if i have less than a full codeword of bases
            if padding == "right": 
                dna_s = dna_s + "A"*num_missing
            elif padding == "left":
                dna_s = "A"*num_missing + dna_s


        if error_check == "erasures":
            erasures = np.zeros(len(dna_s)//symbol_len,dtype=bool)
            _temp = []
            for i,c in enumerate(dna_s):
                if c.upper() not in "ACGT":
                    erasures[i//symbol_len] = True
                    _temp.append("A")
                else:
                    _temp.append(c)
            has_erasures = bool(np.any(erasures))
            if has_erasures: #don't bother if nothing has changed.
                dna_s = "".join(_temp) 
        else:
            has_erasures = False
            erasures = None

        ec = (has_erasures and error_check=="erasures") or (error_check==True)
        #This could fail if padding makes a symbol not in alphabet or alternate_alphabet.
        data = dna_to_bN([dna_s],alphabet,alternate_alphabet)[0]
         
        return self.extract_index(data,ec,erasures)

    def extract_index(self, data: list[int], error_check: bool = False, erasures: np.ndarray|None = None) -> int:
        """
        Extracts the index from the given inner code sequence.

        Args:
            data list[int]: The input data from which to extract the index.
                If a list[int] is given, it is assumed be be inner code symbols. 
            error_check (bool, optional): If True, the inner_codec will be used to 
                attempt to check for errors. Defaults to False.
            erasures (np.ndarray|None, optional): A boolean array indicating which positions are erased. Defaults to None.

        Returns:
            int: The index. or -1 if error_check==True and unrecoverable error found.
        """
        if error_check == False:
            data = data[0:self.inner_k] #extract message
        else:
            data_gf, n_corrected = self.inner_coder.decode(data,errors=True,erasures=erasures) #type:ignore
            data = data_gf.tolist()
            if n_corrected < 0:
                return -1
        if self.index_type == "binary":
            chunk_int = _baseN_to_int(data, self.inner_coder.field.order)
            chunk_index = (chunk_int >> (self.data_chunk_size * 8))
        elif self.index_type == "inner":
            if self.index_location == "middle":
                chunk_index_baseN = data[self.data_symbols:] 
            elif self.index_location == "beginning":
                chunk_index_baseN = data[:-self.data_symbols]
            else:
                raise NotImplementedError("index_location 'end' is not implemented.")
            chunk_index = _baseN_to_int(chunk_index_baseN, self.inner_coder.field.order)
        else:
            raise ValueError("Unknown index type: {}".format(self.index_type)) #should be impossible to get here.
        return chunk_index


#convert base N into DNA.
_default_b32_alphabet = ['GCT', 'ACT', 'AGT', 'CTC', 'TGC', 'GAG', 'GCA', 'ATG', 'AGA', 'AGC', 'CAC', 'CAT', 'CAG', 'CTG', 'TCT', 'GAC', 'GTC', 'GTG', 'ACA', 'ACG', 'ATC', 'CTA', 'CGA', 'CGT', 'TAC', 'TAG', 'TCA', 'TCG', 'TGA', 'TGT', 'GAT', 'GTA']
_default_b32_alphabet_alt = ['ATA', 'AAC', 'CCT', 'TAT', 'CCG', 'TGG', 'CGC', 'CGG', 'GTT', 'GGT', 'GCG', 'TCC', 'CCA', 'GGA', 'ACC', 'AGG', 'TAA', 'GCC', 'AAA', 'CCC', 'GGG', 'GGC', 'TTA', 'TTT', 'GAA', 'AAG', 'CTT', 'TTG', 'TTC', 'AAT', 'CAA', 'ATT']

def find_avoid(seq:str, avoids:list)->tuple[int,int]:
    """find index and length of avoided sequence """
    for a in avoids:
        loc = seq.find(a)
        if loc>0:
            return loc,len(a)
    return -1,0

def longest_match(a:str,b:str):
    def _longest_match(a:str,b:str):
        max_match = 0
        for i in range(len(a)): 
            match = 0
            for offset in range(min(len(a)-i,len(b))):
                if a[i+offset] == b[offset]:
                    match +=1
                else:
                    match = 0
                if match > max_match:
                    max_match = match
        return max_match
    A = a.upper()
    B = b.upper()
    return max(_longest_match(A,B),_longest_match(B,A))


def longest_binder(a:str,b:str):
  A = reverse_complement(a) 
  return longest_match(A,b)

@deprecated("Use bN_to_DNA_optimize instead")
@_check_deprecated
def b32_to_DNA_optimize(file_data:list[ArrayLike],alphabet:list[str], alternate_alphabet:list[str], mask:Union[ArrayLike,None]=None, nmasked:int =-1, penalty_fn:Union[Callable[[str],int],None]=None)->list[Tuple[bytes,int]]:
    return bN_to_DNA_optimize(file_data,alphabet,alternate_alphabet,mask,nmasked,penalty_fn)

@_check_deprecated
def bN_to_DNA_optimize(file_data:list[ArrayLike],alphabet:list[str], alternate_alphabet:list[str], mask:Union[ArrayLike,None]=None, nmasked:int =-1, penalty_fn:Union[Callable[[str],int],None]=None)->list[Tuple[bytes,int]]:
  """ 
    Convert a list of lists of in base N to DNA.  The base (N) is determined by the length of the alphabet.
    if mask or penalty_fn is provided, symbols from alternate_alphabet will be used to minimize the penalty function, or as specified by the mask.

    file_data: 2d list of integral types (symbols)
    mask: list of ints. 0 for alphabet, 1 for alternate alphabet, -1 for don't care.  None for no mask.
    nmasked: number of masked symbols.  -1 for all.
    penalty_fn: function that takes a DNA sequence and returns a score.  penalty_fn(DNA_seq:str)->int
  """      
  if nmasked<0: #mask all
    return [bN_to_DNA_optimize_single(x,alphabet,alternate_alphabet,mask,penalty_fn=penalty_fn) for x in file_data]
  else:
      masked_part = [bN_to_DNA_optimize_single(x,alphabet,alternate_alphabet,mask,penalty_fn=penalty_fn) for x in file_data[0:nmasked]]
      unmasked_part = [bN_to_DNA_optimize_single(x,alphabet,alternate_alphabet,mask=None,penalty_fn=penalty_fn) for x in file_data[nmasked:]]
      return masked_part + unmasked_part

@deprecated("Use bN_to_DNA_optimize_single instead")
@_check_deprecated
def b32_to_DNA_optimize_single(strand_data:ArrayLike, alphabet:list[str], alternate_alphabet:list[str], mask:Union[ArrayLike,None]=None ,penalty_fn=None)->Tuple[bytes,int]:
  return bN_to_DNA_optimize_single(strand_data, alphabet, alternate_alphabet, mask, penalty_fn)

@_check_deprecated
def bN_to_DNA_optimize_single(strand_data:ArrayLike, alphabet:list[str], alternate_alphabet:list[str], mask:Union[ArrayLike,None]=None ,penalty_fn=None)->Tuple[bytes,int]:
  """
    strand_data: 1d list of integral types
    mask: list of ints. 0 for alphabet, 1 for alternate alphabet, -1 for don't care.  None for no mask.
  """
  strand_data = np.array(strand_data)
  
  if mask is not None:
    mask = np.array(mask)
    _m = np.full(len(strand_data),-1,dtype=np.int8)
    _m[:len(mask)] = np.array(mask.copy()) #Probably don't need this copy.
    mask = _m
    mutable_ind = np.where(mask==-1)
    mask[mutable_ind] = 0
    #raise NotImplementedError("mask not implemented yet")
  else:
    mask = np.zeros(len(strand_data),dtype=np.uint8)
    mutable_ind = np.arange(len(strand_data))
    
  alphabet_lookup = np.array(list(zip(alphabet,alternate_alphabet)),dtype="S")
  picks = np.zeros(len(strand_data),dtype=np.uint8)
  picks[0:len(mask)] = mask
  dna_seq = b"".join(alphabet_lookup[strand_data,picks])
  if penalty_fn is None:
     return dna_seq,0
  score = penalty_fn(dna_seq)

  #greedy search, stop when you can't find a better solution one step away.
  #this may end on a local minimum.
  icount = 0
  while True:
    iteration_best_picks = picks.copy()
    iteration_best_score = score
    iteration_dna_seq = dna_seq
    for i in mutable_ind:
      new_picks = picks.copy()
      new_picks[i] = not new_picks[i]
      new_dna_seq = b"".join(alphabet_lookup[strand_data,new_picks])
      new_score = penalty_fn(new_dna_seq)
      if new_score < iteration_best_score:
        iteration_best_picks = new_picks
        iteration_dna_seq = new_dna_seq
        iteration_best_score = new_score
    if iteration_dna_seq == dna_seq:
      break
    if iteration_best_score < score:
      picks = iteration_best_picks
      dna_seq = iteration_dna_seq
      score = iteration_best_score
    icount += 1
  logger.debug(f"iteration {icount} picks: {iteration_best_picks}") 

    
  return dna_seq,score

@deprecated("Use bN_to_DNA_optimize instead")
@_check_deprecated
def b32_to_DNA(file_data:list[list[int]],alphabet:list[str], alternate_alphabet:list[str], avoid_seq:list[str] = [])->list[str]:
    """ with avoids, TODO: depricate """
    dna = []
    for strand in file_data:
        _t = [alphabet[x] for x in strand]
        _s = "".join(_t)
        ind,l = find_avoid(_s,avoid_seq)
        _last_s = ""
        while ind>0:
            print("here")
            if ind%3==0:
                rep_index =ind//3
            else:
                rep_index = ind//3+1
            _t[rep_index] = alternate_alphabet[strand[rep_index]]
            _last_s = _s
            _s= "".join(_t)
            if _last_s == _s:
                raise Exception("Can't find solution")
            
            ind,l = find_avoid(_s,avoid_seq)
        dna.append(_s)
    return dna

@_check_deprecated
def dna_to_bN(dna: Union[list[str],list[bytes]] ,alphabet:list[str], alternate_alphabet:list[str])->list[list[int]]:
    """ takes a list of strings and converts them to a list of lists of base N ints"""

    if isinstance(dna[0],bytes): #assume the rest are bytes too.
        dna = [x.decode() for x in typing.cast(list[bytes],dna)]

    symbol_len = len(alphabet[0])
    #build the reverse lookup table
    bNlut = {}
    for ind in range(len(alphabet)):
        bNlut[alphabet[ind]] = ind
        bNlut[alternate_alphabet[ind]] = ind


    bNdatalist:list[list[int]] = []
    for d in dna:
        bNdata:list[int] = []
        for ind in range(0,len(d),symbol_len):
            w = d[ind:ind+symbol_len] 
            bNdata.append(bNlut[w])
        bNdatalist.append(bNdata)
    return bNdatalist

@deprecated("Use dna_to_bN instead")
@_check_deprecated
def dna_to_b32(dna: Union[list[str],list[bytes]] ,alphabet:list[str], alternate_alphabet:list[str])->list[list[int]]:
    assert len(alphabet) == 32
    return dna_to_bN(dna,alphabet,alternate_alphabet)


@_check_deprecated
def dna_to_bytes(dna_seq: str, alphabet: list[str]=_default_b32_alphabet, alternate_alphabet: list[str]=_default_b32_alphabet) ->  tuple[bytes, list[int]]:
    """Convert a DNA sequence to bytes with zero padding.

    This function takes a DNA sequence and converts it into a byte representation.
    It assumes the alphabet length and base are the same.
    The function ensures that the DNA sequence is properly decoded into bytes, with
    zero padding applied as necessary to align the data.

    Args:
        dna_seq (str): The DNA sequence to be converted.
        alphabet (list[str]): The primary set of base alphabet used, in order, for encoding.
        alternate_alphabet (list[str]): The alternate (aka synonymous) alphabet used, in order, for encoding.

    Returns:
        bytes: The byte representation of the DNA sequence.
        list[int]: a mask for alternate symbols.  0 for symbol from alphabet, 1 for symbol from alternate alphabet, -1 for don't care.
    """
    if len(alphabet) != len(alternate_alphabet):
        raise ValueError("alphabet and alternate_alphabet must be the same length")
    if len(alphabet) < 2:
        raise ValueError("alphabet and alternate_alphabet must be at least 2 long")
    if len(dna_seq) % len(alphabet[0]) != 0:
        raise ValueError("DNA sequence length must be a multiple of the symbol length")

    base = len(alphabet)
    symbol_len = len(alphabet[0])

    #create a mask for the DNA sequence
    mask = [0]*(len(dna_seq)//symbol_len)
    for i in range(len(mask)):
        symbol = dna_seq[i*symbol_len:(i+1)*symbol_len]
        if symbol in alphabet:
            mask[i] = 0
        elif symbol in alternate_alphabet:
            mask[i] = 1
        else:
            raise ValueError("DNA sequence contains invalid symbol: {}".format(symbol))

    #convert the DNA sequence to base N
    bN_seq = dna_to_bN([dna_seq], alphabet, alternate_alphabet)[0]
    int_value = _baseN_to_int(bN_seq, base)
    num_alphabet = len(dna_seq)/len(alphabet[0])
    num_bits = num_alphabet * np.log2(base)
    if _is_pow_two(base):
        num_bits = int(np.round(num_bits)) #just incase log2 returns with a rounding error.
    else:
        num_bits = int(np.ceil(num_bits))
    num_bytes = (num_bits + 7) // 8 #only works if num_bits is an int
    
    return int_value.to_bytes(num_bytes, 'little'), mask

def chunk(b:bytes|bytearray,size:int):
    """break into list of size sized chunks"""
    chunks = []
    for i in range(0, len(b), size):
        chunks.append( b[i:i + size] )
    return chunks

def insert_bytes(data:bytes, insert:bytes, chunk_len:int, num_inserts:int) -> bytes:
    """Insert bytes into a byte array num_inserts times at chunk_len intervals.  i.e. 
       the returned bytes will have the insert bytes every chunk_len bytes.

    Args:
        data (bytes): The original byte array.
        insert (bytes): The bytes to be inserted.
        chunk_len (int): The length of each chunk.
        num_inserts (int): The number of insertions to be made.

    Returns:
        bytes: A list of byte chunks with the inserted bytes.

    See also:
        remove_bytes: The inverse of this function.
    """
    data_ba = bytearray(data)
    for i in range(num_inserts):
        ins_index = i * chunk_len
        data_ba[ins_index:ins_index] = insert
    return bytes(data_ba)

def pad_data(data:bytes,block_size:int,padding_data:bytes|str = "random") -> bytes:
    """Pad data to a multiple of block_size.  The padding is added to the end of the data.
    
    Args:
        data (bytes): bytes object to be padded.
        block_size (int): The block size to pad to. (return bytes length % block_size == 0)
        padding_data (bytes|str, optional): The padding data to be added. Defaults to "random".
    Returns:
        bytes: The padded bytes.
    """
    padding_size = block_size - len(data) % block_size 
    if isinstance(padding_data,bytes):
        if len(padding_data) < padding_size:
            raise ValueError("padding data is too small")
    if isinstance(padding_data,str):
        if padding_data == "random":
            padding_data = np.random.bytes(padding_size)
        else:
            raise ValueError("padding data must be bytes or 'random'")
    return data + padding_data[:padding_size]

def remove_bytes(data:bytes, insert:int|bytes, chunk_len:int, num_inserts:int) -> bytes:
    """Remove bytes from a byte array at specified intervals.  This is the inverse of insert_bytes.

    Args:
        data (bytes): The original byte array.
        insert_len (int|bytes): The length of the inserted bytes to be removed.  If insert_len 
            is bytes, its length will be used, and the contents of the deleted bytes will be checked.
        num_inserts (int): The number of insertions to be removed.

    Returns:
        bytes: The modified byte array with the inserted bytes removed.
    """
    have_insert_seq = False
    if isinstance(insert,bytes):
        insert_len = len(insert)
        have_insert_seq = True
    elif isinstance(insert,int):
        if insert <= 0:
            raise ValueError("insert must be a positive integer")   
        insert_len:int = insert
    else:
        raise ValueError("insert must be a bytes or int")
    
    data_ba = bytearray(data)
    for i in reversed(range(num_inserts)):
        ins_index = i * chunk_len
        if have_insert_seq:
            if data_ba[ins_index:ins_index + insert_len] != insert:
                raise ValueError("insert bytes do not match bytes to be removed")
        del data_ba[ins_index:ins_index + insert_len]
    return bytes(data_ba)


########################
# Sector 0 and 1 funcs #
########################


def sector_1_codec():
    """Returns a BaseNBlockCodec object with parameters suitable for encoding sector 1 of the SyNCODER format."""
    return BaseNBlockCodec(inner_alphabet_size=32,
                             inner_d=5,
                             inner_n=70//3, 
                             n_strands=255,
                             n_redundant_strands=50,
                             max_strand_index=2**(5*3)-1,#32,767 strands max.
                             index_type="inner")

def generate_sector1(codec:BaseNBlockCodec,alphabets:list[list[str]],vendor_id:str, file_meta_data:dict, primer_len:int=40, length:int=-1) -> list[bytes]:
    """Generates the sector 1 object for the SyNCODER format.

    Args:
        alphabets (list of list of str): A list of alphabets, where each alphabet is a list of strings representing the symbols in that alphabet.
        vendor_id (str): A DNA string representing the vendor ID. 
        file_meta_data (dict): A dictionary containing metadata about the files being encoded.
        primer_len (int, optional): The length of the primers to be used in sector 1. Defaults to 40.
        length (int, optional): The number of strands in the sector 1 object. If -1, the number of strands will be determined automatically. Defaults to -1.

    Returns:
        list[bytes]: A list of bytes representing the encoded sector 1 object.
    """

    assert len(vendor_id) == 35 #required by spec.
    s1codec = sector_1_codec()
    sector1 = codec.generate_sector1(alphabets,vendor_id,primer_len,file_meta_data)

    if length>=0:
        nstarnds_ashex = hex(length)[2:].rjust(4,'0')
        id_parts = sector1["id"].split("-")
        id_parts[1] = nstarnds_ashex
        sector1["id"] = "-".join(id_parts)

    s1json = json.dumps(sector1,separators=(',', ':')).encode('utf-8')

    padding = s1codec.data_chunk_size - (len(s1json) % s1codec.data_chunk_size)
    if padding != s1codec.data_chunk_size:
        # Distribute padding bytes by inserting at most one space after commas
        new_chars = bytearray(b" ") #put one space at the start.
        rem = padding-1
        for c in s1json:
            new_chars.append(c)
            if c == ',' and rem > 0:
                new_chars.append(ord(' ')) # add a space after the comma
                rem -= 1
        if rem > 0: #append any remaining spaces at the end (probably wont happen)
            new_chars.extend(b" " * rem)
        s1json_padded = bytes(new_chars)
        assert json.loads(s1json_padded) == sector1, "Padded JSON does not match original data"
        s1json = s1json_padded

    encoded_s1 = []
    cbstart = 0
    istart = 0
    while cbstart < len(s1json): 
        encoded_s1_block= s1codec.encode(s1json[cbstart:(cbstart+s1codec.block_capacity_bytes)],index_start=istart) 
        istart+=len(encoded_s1_block)
        cbstart+=s1codec.block_capacity_bytes
        encoded_s1 += encoded_s1_block
    
    #reoncode sector 1 with updated id.
    if length<0:
        #update sector1 id with number of strands in s1.
        return generate_sector1(codec,alphabets,vendor_id,file_meta_data,primer_len,length=len(encoded_s1))

    #convert to base32 pad with a random base to meet the 70 base requirement for sector 1.
    s1DNA = [x[0]+bytes(np.random.choice([b"A",b"C",b"T",b"G"])) for x in b32_to_DNA_optimize(encoded_s1,_default_b32_alphabet,_default_b32_alphabet_alt)]
    s1DNA_with_primers = [sector01.s1fp_ext.encode("utf-8") + x + sector01.s1rp_rc_ext.encode("utf-8") for x in s1DNA]
    return s1DNA_with_primers