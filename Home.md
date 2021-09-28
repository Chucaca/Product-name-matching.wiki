I - Mục tiêu

Group tên sản phẩm theo tương đồng về string thành 1 nhóm các sản phẩm

Phân lại nhóm sản phẩm từ Now hiện tại đang phân nhóm không chính xác

Data gồm tên sản phẩm thuộc ngành hàng FnB từ Now

II - Technical skill

Sử dụng fuzzy matching để nhóm các tên sản phầm tương tự nhau

File code: 

Ví dụ:

B1 : Tách string thành n-grams

n-grams là khái niệm được sử dụng nhiều trong text mining và NLP được hiểu như việc tách string thành từng cụm n phần tử

Ví dụ: tách string thành 3-grams

# tạo n-grams function trong python

def ngrams(string):
    string = re.sub(r"(([$&+,:;=?@#|ơ'<>.^*()%!-]|\d)+?)",r'', string)
    ngrams = zip(*[string[i:] for i in range(3)])  # thay đổi number để tạo n-gram, ở đây là 3
    return [''.join(ngram) for ngram in ngrams]

B2: Tạo TF-IDF vector từ n-grams

 TF-IDF (frequency-inverse document frequency) trong đó TF - term frequency đo sự xuất hiện của từ đó trong toàn bộ string và IDF-inverse document frequency logarithm số từ trong string cho số từ trong toàn bộ văn bản

TF đo sự quan trọng của n-gram trong toàn bộ string, tuy nhiên một số n-gram trong string không mang nhiều ý nghĩa. Ví dụ “+1 ” ở đây không mang ý nghĩa gì nhưng nó xuất hiện nhiều trong string nên TF tính cụm n-gram này có sự quan trọng cao nên sử dụng IDF sẽ giúp làm giảm sự quan trọng của những n-grams này khi so sánh các strings bằng cách tính sự xuất hiện của n-grams trong toàn bộ văn bản. Với những từ xuất hiện nhiều trong toàn bộ văn bản, sẽ càng mang lại ít thông tin trong string nên IDF sẽ tính độ quan trọng thấp cho những từ này và bị bỏ qua khi so sánh các strings.

# Tính TF-IDF cho từng cụm n-grams trong string
vectorizer = TfidfVectorizer(analyzer=ngrams)

B3: Chuyển n-grams và TF-IDF thành sparse matrix để sử dụng trong việc build model SciKit Learns

tfidf_matrix = vectorizer.fit_transform(names)

B4: Tính Cosine Similarity giữa các strings dựa trên TF-IDF của các n-grams

Cosine similarity đo sự tương đồng giữa các strings không phụ thuộc vào độ dài của strings.

CT Cosine similarity: Cosine Similarity đo cosine góc giữa 2 vectors n-dimensional trong không gian đa chiều.

Lưu ý: Ta có thể tính Cosine Simlarity trực tiếp từ sklearn tuy nhiên sklearn tính và lưu trữ tất cả các similarities trong khi ta chỉ quan tâm đến những thăng có độ tương đồng cao nhất → với những bộ dữ liệu lớn sử dụng thư viện này có thể dẫn tới việc tràn memory trên máy nhỏ → các DS ở ING Wholesale Banking Advanced Analytics khuyến nghị nên sử dựng thư viện sparse_dot_topn thay vì sklearn

# Sử dụng thư viện sparse_dot_topn để tính Cosine similarity giữa các strings:

def awesome_cossim_top(A, B, ntop, lower_bound=0):
    # force A and B as a CSR matrix.
    # If they have already been CSR, there is no overhead
    A = A.tocsr()
    B = B.tocsr()
    M, _ = A.shape
    _, N = B.shape
 
    idx_dtype = np.int32
 
    nnz_max = M*ntop
 
    indptr = np.zeros(M+1, dtype=idx_dtype)
    indices = np.zeros(nnz_max, dtype=idx_dtype)
    data = np.zeros(nnz_max, dtype=A.dtype)
    
    ct.sparse_dot_topn(
        M, N, np.asarray(A.indptr, dtype=idx_dtype),
        np.asarray(A.indices, dtype=idx_dtype),
        A.data,
        np.asarray(B.indptr, dtype=idx_dtype),
        np.asarray(B.indices, dtype=idx_dtype),
        B.data,
        ntop,
        lower_bound,
        indptr, indices, data)
    return csr_matrix((data,indices,indptr),shape=(M,N))
    
#  Lấy top 10 with similarity above 0.8
t1 = time.time()
matches = awesome_cossim_top(tfidf_matrix, tfidf_matrix.transpose(), 10, 0.8)
t = time.time()-t1
print("SELFTIMED:", t)

B5: Group các tên sản phẩm thành nhóm có cosine similarity cao

# tạo coordinate matrix để lấy row và column
coo_matrix = matches.tocoo()

# group các rows từ coo_matrix dựa trên cosine similarity

group_lookup = {}

def find_group(row, col):
    # If either the row or the col string have already been given
    # a group, return that group. Otherwise return none
    if row in group_lookup:
        return group_lookup[row]
    elif col in group_lookup:
        return group_lookup[col]
    else:
        return None


def add_vals_to_lookup(group, row, col):
    # Once we know the group name, set it as the value
    # for both strings in the group_lookup
    group_lookup[row] = group
    group_lookup[col] = group


def add_pair_to_lookup(row, col):
    # in this function we'll add both the row and the col to the lookup
    group = find_group(row, col)  # first, see if one has already been added
    if group is not None:
        # if we already know the group, make sure both row and col are in lookup
        add_vals_to_lookup(group, row, col)
    else:
        # if we get here, we need to add a new group.
        # The name is arbitrary, so just make it the row
        add_vals_to_lookup(row, row, col)
        
for row, col in zip(coo_matrix.row, coo_matrix.col):
    if row != col:
        add_pair_to_lookup(names[row], names[col])


