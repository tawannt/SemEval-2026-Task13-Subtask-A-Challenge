### ❌ Các Features CẦN LOẠI BỎ (Toxic/Leaky Features)

Đây là những feature mang tính "độc hại" cao, dễ làm mô hình học vẹt theo ngôn ngữ (Language) hoặc thể loại code (Domain) thay vì phân biệt AI/Human. Việc giữ lại chúng sẽ khiến mô hình sụp đổ khi gặp ngôn ngữ mới trên tập test.

| Tên Feature / Nhóm Feature | Rủi ro cốt lõi (Tại sao phải drop?) |
| :--- | :--- |
| `semicolon_density` | Bị chia cắt hoàn toàn bởi ngôn ngữ (C++/Java ép buộc, Python không có). Phá nát mô hình khi infer trên Go/JS. |
| `try_catch_density` | Gây nhiễu nặng vì ngôn ngữ như C không có try-catch. |
| `null_check_density` | Mỗi ngôn ngữ check null một kiểu (Python dùng `None`, C dùng `NULL`, Go check `err`). |
| `branch_density` & `loop_density` | Phản ánh "thể loại code" (algorithmic code có mật độ cao, production code có mật độ thấp) chứ không phản ánh AI hay người viết. |
| `indent_mean` | Bị overfit vào convention của ngôn ngữ (Python thường là 4 spaces, JS/C++ là 2 spaces hoặc tabs). |
| `keyword_operator_ratio` | Hoàn toàn phụ thuộc vào cú pháp của từng ngôn ngữ cụ thể. |
| `comment_line_ratio` & `doc_marker_density` | Học bias của loại task (thuật toán vs. production) chứ không phải do tác giả. |
| **Count-vectorizer rác của LLM** | Việc đếm các cụm từ như `"Here is the code"` sẽ bị overfit vào các LLM cũ (như GPT-3.5) và vô tác dụng với các model mới. |
| **AST-based Features** | Bất kỳ feature nào yêu cầu parse AST (như GraphCodeBERT). Sẽ gãy vụn khi gặp ngôn ngữ không hỗ trợ parser chuẩn (Go, PHP, C#). |

---

### ✅ Các Features CẦN THÊM (OOD-Robust Features)

Hãy chuyển hướng sang các feature độc lập với ngôn ngữ (Language-agnostic), tập trung vào cấu trúc (Structure), lý thuyết thông tin (Information Theory) và hành vi gõ phím (Typist Dynamics).

#### 1. Nhóm Structural & Information Theory (Cấu trúc & Mức độ nén)
*   **Token-Shape n-grams (Cực kỳ hiệu quả):** Chuyển code thô thành các định dạng shape (VD: `[a-z]+` -> `w`, `[A-Z][a-z]+` -> `C`, số -> `N`, ngoặc -> `B`). Sau đó tính TF-IDF của character/shape n-grams (size 3-5). Giúp nắm bắt sự đều đặn trong quỹ đạo code của AI.
*   **Compression Ratio (Zlib/LZMA Entropy):** Tỉ lệ nén `len(compressed) / len(raw)` bằng thư viện `zlib` trên code raw hoặc cụm identifier. Code AI nén tốt hơn vì có độ dự đoán cao, code người nén kém hơn.
*   **Nesting Entropy (Độ biến thiên thụt lề):** Tính *độ biến thiên* (Δ depth) của độ sâu nesting giữa các dòng thay vì lấy max depth. Code người lồi lõm cục bộ, code AI phân tầng mượt mà.

#### 2. Nhóm Human Imperfection (Dấu vết sự không hoàn hảo của con người)
*   **Typo / Lexical Edit Distance:** Tính pairwise Levenshtein distance giữa các tên biến (identifiers) và Variance của độ dài các tên biến. Con người hay gõ tắt/sai (`usr`, `usr_id`), AI gõ rất chuẩn và đồng nhất.
*   **Comment vs Code Asymmetry:** Tính variance khoảng cách (số dòng) giữa các comment và tỉ lệ `len(comment) / len(code block)`. Con người viết comment tập trung thành cụm, AI rải comment rất đều đặn.
*   **Code "Dead-ends":** Dùng Regex tìm các dòng code bị comment-out (bắt đầu bằng `//` hoặc `#` nhưng chứa operator/dấu ngoặc `[=+\{\}]`). Con người để lại "tàn tích", AI hiếm khi sinh ra code logic bị comment.

#### 3. Nhóm AI-generation Artifacts (Dấu vết sinh tự động của LLM)
*   **Defensive Overcoding Index:** Tỉ lệ số lượng toán tử điều kiện (`==`, `!=`, `<`, `>`) chia cho số dòng thực thi. AI sinh code hay check lỗi phòng thủ (bounds, null) máy móc ở đầu hàm.
*   **Symmetry Pattern:** Tính độ lệch chuẩn `std(len(branch_1), len(branch_2), ...)` của các khối switch/case hoặc if/else. AI thường format các nhánh với độ dài cực kỳ cân bằng (std tiến về 0).
*   **Vocabulary Burstiness:** Đếm sự phân bổ từ vựng. Con người lặp lại từ vựng theo từng cụm (bursts), AI phân phối rải rác và đều đặn hơn.

#### 4. Nhóm OOD-Safe Statistical & Deep Learning Features
*   **Line length Autocorrelation:** Tính tương quan tự thân (Autocorrelation) lag-1, lag-2 của chuỗi độ dài từng dòng `[L1, L2, ..., Ln]`. Template của AI mạch lạc nên autocorrelation rất cao.
*   **Whitespace-to-Char Ratio & Consistency:** Tính tỉ lệ khoảng trắng nội bộ (giữa các toán tử, bỏ qua trailing whitespace) và độ nhất quán của nó. AI format chuẩn xác và nhất quán do tokenizer pre-training.
*   **BPE Tokenizer Fragmentation Ratio:** Tính tỉ lệ `len(tokens) / len(chars)` bằng tokenizer như `tiktoken`. Code AI tối ưu cho context window nên tỉ lệ này thăng bằng (0.25 - 0.3). Code người có nhiều biến dị khiến token bị băm nhỏ, làm tỉ lệ dâng cao.
*   **MinHash Signatures (Internal Collision):** Dùng MinHash LSH array từ character 4-gram để tính tỉ lệ va chạm cục bộ. AI thường xài lại motif cấu trúc nên tỉ lệ internal collision cao hơn.
