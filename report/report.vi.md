# Siêu phân giải ảnh cho ảnh chất lượng thấp

**Nghiên cứu so sánh giữa nội suy cổ điển và các phương pháp học sâu dưới góc nhìn của đánh đổi Nhận thức–Méo (Perception–Distortion Tradeoff)**

---

**Môn học:** Đại học FPT — Thạc sĩ Trí tuệ Nhân tạo
**Đề tài:** #2 — Siêu phân giải ảnh cho ảnh chất lượng thấp (Image Super-Resolution for Low-Quality Images)
**Tác giả:** *[Tên học viên]*
**Ngày:** Tháng 5/2026

---

## Tóm tắt (Abstract)

Siêu phân giải ảnh đơn (Single-Image Super-Resolution — SISR) là bài toán khôi phục một ảnh độ phân giải cao (HR) hợp lý từ một quan sát có độ phân giải thấp (LR). Hàng thập kỷ nghiên cứu đã sản sinh ra hai họ giải pháp tách biệt: các nhân nội suy (interpolation kernel) tất định tối thiểu hoá sai số tái tạo, và các mô hình sinh học (learned generative model) cho ra ảnh sắc nét, chân thực hơn. Hai họ này không chỉ là hai cách hiện thực của cùng một ý tưởng — chúng tối ưu hoá **các mục tiêu khác nhau**, và phương pháp thắng ở chỉ số này thường thua ở chỉ số khác.

Báo cáo này benchmark tám phương pháp SR (bốn bộ nội suy cổ điển, một baseline CNN nông, một baseline transformer, và hai mô hình học sâu dựa trên GAN) trên bốn tập kiểm tra chuẩn (Set5, Set14, BSD100, Urban100) ở tỉ lệ ×4, sử dụng ba chỉ số phủ cả hướng méo (PSNR, SSIM) và hướng nhận thức (LPIPS). Mẫu hình thực nghiệm rõ ràng và tái lập được: **SwinIR thắng mọi ô méo (PSNR và SSIM trên cả bốn tập); ESRGAN thắng mọi ô nhận thức (LPIPS trên cả bốn tập); hai mô hình là khác nhau.** Không có phương pháp đơn lẻ nào thống trị cả hai trục. Đây không phải là khiếm khuyết; đó chính là đánh đổi nhận thức–méo (Blau & Michaeli, 2018) hiện hữu trong dữ liệu của chúng tôi — và mô hình SR transformer hiện đại không phá vỡ đường cong, nó chỉ đẩy phía méo xa hơn.

Chúng tôi mở rộng so sánh bằng một thí nghiệm bất tương xứng suy giảm (degradation-mismatch experiment) cho thấy: mô hình được huấn luyện cho suy giảm thực tế (Real-ESRGAN) sụp đổ trong điều kiện LR bicubic học thuật, trong khi mô hình được huấn luyện cho điều kiện học thuật (ESRGAN) sụp đổ dưới suy giảm thực tế. Chúng tôi cũng báo cáo độ trễ suy luận: các mô hình học sâu tốn nhiều hơn bicubic ba bậc độ lớn (orders of magnitude) tài nguyên tính toán trên mỗi ảnh. Kết hợp lại, các kết quả cho thấy không có phương pháp SR đơn nào là "tốt nhất" — phương pháp đúng phụ thuộc vào chỉ số bạn quan tâm, suy giảm bạn đối mặt, và ngân sách tính toán bạn có.

Toàn bộ mã nguồn, checkpoint đã huấn luyện, và registry mô hình bất biến đã tạo ra các con số này có thể tái lập bằng một lệnh duy nhất (xem Phụ lục B).

---

## Mục lục

1. [Giới thiệu](#1-giới-thiệu)
2. [Nền tảng và công trình liên quan](#2-nền-tảng-và-công-trình-liên-quan)
3. [Phương pháp luận](#3-phương-pháp-luận)
4. [Hiện thực](#4-hiện-thực)
5. [Kết quả thực nghiệm](#5-kết-quả-thực-nghiệm)
6. [Thí nghiệm bất tương xứng suy giảm](#6-thí-nghiệm-bất-tương-xứng-suy-giảm)
7. [Thảo luận](#7-thảo-luận)
8. [Kết luận và hướng phát triển](#8-kết-luận-và-hướng-phát-triển)
9. [Tài liệu tham khảo](#9-tài-liệu-tham-khảo)
10. [Phụ lục](#phụ-lục)

---

## 1. Giới thiệu

### 1.1 Phát biểu bài toán

Cảm biến máy ảnh, ống kính, bộ mã hoá JPEG, phép giảm kích thước phục vụ băng thông — mỗi mắt xích trong chuỗi tạo ảnh đều là một toán tử mất thông tin (lossy operator). Đến khi một ảnh số đến được màn hình người dùng, nó đã mất độ phân giải do lấy mẫu không gian của cảm biến, mất độ sắc nét do hàm trải điểm (point-spread function) của ống kính, và mất chi tiết tần số cao do nén và lấy mẫu lại. Mục tiêu của siêu phân giải ảnh đơn (SISR) là đảo ngược càng nhiều mất mát này càng tốt: cho trước một ảnh LR `X`, tạo ra một ảnh HR `Y` mà khi giảm kích thước trở lại sẽ cho ra `X`.

Một cách hình thức, mô hình thuận (suy giảm) là

```
X = D(Y) + n
```

trong đó `D` là hợp các phép làm mờ, giảm kích thước và (trong cài đặt thực tế) nén, còn `n` là nhiễu quan sát. SR là phép nghịch của ánh xạ này. Vì `D` thu gọn nhiều ảnh HR khác nhau về cùng một quan sát LR, phép nghịch là **không duy nhất**: vô số tái tạo HR hợp lý đều phù hợp với một LR cho trước. Đây là khó khăn trung tâm.

### 1.2 Tại sao bài toán này khó trong thực tế

Tính không duy nhất gây ra hai hệ quả quan trọng cho việc đánh giá một phương pháp:

1. **Các đầu ra hợp lệ khác nhau bất đồng với nhau.** Hai tái tạo "đúng" khác nhau của một khuôn mặt từ thumbnail 16×16 có thể cho ra màu mắt và kết cấu da hoàn toàn khác — cả hai đều nhất quán với quan sát LR, không cái nào khớp với bất kỳ ground truth HR cụ thể nào.
2. **Các mục tiêu khác nhau ưa các đầu ra khác nhau.** Một phương pháp tối thiểu hoá sai số bình phương trung bình so với một tham chiếu HR sẽ cho ra *trung bình* của tất cả các tái tạo hợp lý, mịn và mờ. Một phương pháp tối thiểu hoá khoảng cách nhận thức so với ảnh tự nhiên sẽ cho ra một tái tạo sắc nét, thực tế — nhưng có thể *sai*.

Đây chính là đánh đổi nhận thức–méo (Blau & Michaeli, 2018), và là chỗ neo lý thuyết của báo cáo này. Chúng tôi sẽ chỉ ra một cách thực nghiệm rằng đánh đổi này hiển hiện trong mọi so sánh chúng tôi thực hiện.

### 1.3 Các trường hợp sử dụng quyết định chỉ số

Các ứng dụng khác nhau quan tâm các điểm khác nhau trên đường cong đánh đổi:

- **Ảnh chẩn đoán** (y tế, khoa học, vệ tinh): cần độ trung thực cao với tín hiệu gốc. Một tái tạo "thực tế" mà ảo tưởng cấu trúc thực sự nguy hiểm. Các chỉ số kiểu PSNR là quan trọng.
- **Giải trí** (phục chế phim, nâng độ phân giải game): cần đầu ra sắc nét, đẹp mắt. Độ trung thực pixel ít quan trọng hơn chất lượng cảm nhận. Các chỉ số kiểu LPIPS là quan trọng.
- **Pháp y** (CCTV, giám sát): không cần cái nào trong hai — cần sự trung thực về tính bất định. Hầu hết các phương pháp SR đã công bố không phù hợp; đây là bài toán mở.

Không có phương pháp SR đơn lẻ nào phục vụ được cả ba. Luận điểm trung tâm của báo cáo này là *lựa chọn phương pháp phụ thuộc vào chỉ số bạn quan tâm*, và chỉ số phụ thuộc vào use case.

### 1.4 Đóng góp

Báo cáo này đóng góp:

1. **Một so sánh thực nghiệm có kiểm soát** tám phương pháp SR trên bốn benchmark chuẩn ở tỉ lệ ×4, với ba chỉ số (PSNR, SSIM, LPIPS) cho từng benchmark, tính theo quy ước kênh Y + cắt biên (border shave) mà tài liệu đã công bố sử dụng, để các con số trực tiếp so sánh được.
2. **Một trực quan hoá nhận thức–méo** đặt mọi cặp (phương pháp, benchmark) lên biểu đồ phân tán PSNR × LPIPS, cho thấy đánh đổi trong dữ liệu của chúng tôi thay vì trích dẫn nó một cách trừu tượng.
3. **Một thí nghiệm bất tương xứng suy giảm** định lượng mức độ phụ thuộc của con số báo cáo của một mô hình vào việc suy giảm test khớp với suy giảm huấn luyện. Chúng tôi tìm thấy Real-ESRGAN — mô hình "hiện đại" nhất trong so sánh — đạt điểm thấp nhất theo PSNR trên các tập test LR học thuật mặc dù kiến trúc nó chặt chẽ tiên tiến hơn ESRGAN — đơn thuần vì suy giảm test không khớp với điều nó được huấn luyện.
4. **Một phân tích độ trễ và tham số** cho thấy các mô hình học sâu tốn ~10³× nhiều tài nguyên tính toán hơn bicubic trên mỗi ảnh, đặt câu hỏi "triển khai mô hình nào" trong khung nhận biết chi phí.
5. **Một pipeline tái lập với versioning mô hình bất biến**: mọi lần huấn luyện sinh ra một checkpoint mới có version, mọi con số benchmark đều truy nguyên được tới cặp `(mô hình, version)` cụ thể, và toàn bộ pipeline tái lập được từ `download → train → eval → report` (Phụ lục B).

### 1.5 Cấu trúc báo cáo

Mục 2 tổng quan tài liệu về nội suy cổ điển, SR dựa trên học, và đánh đổi nhận thức–méo. Mục 3 định nghĩa mô hình suy giảm, kỷ luật chia tập dữ liệu, và quy ước tính chỉ số. Mục 4 mô tả phần hiện thực, bao gồm hệ thống versioning mô hình. Mục 5 trình bày kết quả định lượng và định tính. Mục 6 báo cáo thí nghiệm bất tương xứng suy giảm. Mục 7 thảo luận ý nghĩa kết quả cho triển khai thực tế. Mục 8 kết luận.

---

## 2. Nền tảng và công trình liên quan

### 2.1 Siêu phân giải ảnh đơn: thiết lập hình thức

Một ảnh độ phân giải cao `Y ∈ ℝ^{sH × sW × 3}` được quan sát thông qua một toán tử suy giảm `D` cho ra một ảnh độ phân giải thấp `X ∈ ℝ^{H × W × 3}`:

```
X = D(Y) + n,    D: ℝ^{sH × sW × 3} → ℝ^{H × W × 3}
```

trong đó `s` là hệ số tỉ lệ nguyên (chúng tôi dùng `s = 4` xuyên suốt) và `n` là nhiễu quan sát. Trong cài đặt *học thuật* đơn giản nhất, `D` là một nhân bicubic đơn áp dụng lên ảnh HR và `n = 0`; đây là quy ước mà mọi benchmark SR đã công bố sử dụng, và là cái chúng tôi dùng cho so sánh chính. Trong cài đặt *thực tế*, `D` là hợp của làm mờ quang học, lấy mẫu dưới-pixel, nhiễu cảm biến và nén JPEG — gần hơn với điều thực sự sinh ra một ảnh độ phân giải thấp trong thực tế. Thí nghiệm bất tương xứng suy giảm (§6) khai thác cả hai chế độ.

Bài toán nghịch là không đặt chỉnh (ill-posed): `D` là ánh xạ nhiều-một, nên cho trước quan sát LR `X`, tập các ảnh HR nhất quán với `X` là lớn. Bất kỳ phương pháp SR nào cũng cam kết một điểm cụ thể trong tập đó, hoặc ngầm định thông qua nhân nó sử dụng (phương pháp cổ điển) hoặc tường minh qua hàm mất mát nó tối thiểu hoá (phương pháp học). Khác biệt giữa các phương pháp là khác biệt về *điểm nào* chúng cam kết.

### 2.2 Nội suy cổ điển

Siêu phân giải cổ điển nâng độ phân giải bằng cách *nội suy* lưới pixel LR lên lưới HR. Không có mô hình, không có học, và không có khái niệm "ảnh tự nhiên" — chỉ có một nhân quyết định cách trộn các pixel LR để điền các pixel HR. Bốn nhân kinh điển trong báo cáo này là nearest-neighbour, bilinear, bicubic (Keys, 1981) và Lanczos.

**Nearest-neighbour** sao chép mỗi pixel LR `s × s` lần. Nó nhanh và bảo toàn hoàn hảo các giá trị màu LR, nhưng đầu ra bị "khối hoá" — mỗi pixel HR bằng đúng một trong các pixel LR, nên cấu trúc tần số cao thẳng hàng với lưới LR sống sót trong khi mọi thứ khác trở thành các bậc thang. Về mặt số, nearest cho PSNR *tệ nhất* (vì mọi pixel đầu ra đều ở vị trí LR nguyên, không phải vị trí HR đã lấy mẫu lại bicubic), nhưng thú vị là đôi khi cho *một trong các* điểm LPIPS *tốt nhất* trên các benchmark có nhiều kết cấu — các pixel sai nhưng sắc nét nhìn "thực" hơn với một chỉ số nhận thức học được, so với các pixel đúng nhưng mịn.

**Bilinear** lấy trung bình bốn hàng xóm LR gần nhất, có trọng số theo khoảng cách dưới-pixel. Nhân là hàm tam giác khả tách trong `x` và `y`. Đầu ra mịn hơn nearest nhưng mờ, vì nhân tam giác giảm cường độ các tần số cao.

**Bicubic** (Keys, 1981) sử dụng một nhân bậc ba trên 16 hàng xóm LR gần nhất. Công thức Keys `h(x) = (a+2)|x|³ − (a+3)|x|² + 1` cho `|x| ≤ 1` (và một đa thức khác cho `1 < |x| ≤ 2`) với `a = -0.5` là cái mà MATLAB `imresize` và PIL's `BICUBIC` hiện thực. Đây là *baseline mặc định* trong các bài báo SR: mọi bảng PSNR/SSIM đã công bố đều bắt đầu bằng một hàng bicubic, và các phương pháp SR thường được báo cáo như cải thiện so với nó.

**Lanczos** sử dụng một nhân sinc cửa sổ `L(x) = sinc(x) · sinc(x/a)` cho `|x| < a` (thường `a = 3`). Nó bảo toàn các tần số cao hơn bicubic với chi phí gợn nhẹ (ringing) gần các biên sắc. Trong kết quả của chúng tôi, đây là baseline cổ điển mạnh nhất theo PSNR, dù chỉ hơn bicubic ~0.1–0.4 dB.

Không phương pháp nào trong số này có thể tạo ra nội dung tần số không có trong quan sát LR — chúng là các bộ lọc tuyến tính hoạt động trên một tập mẫu cố định. Chi tiết HR khôi phục được là *nội suy*, không phải *ảo giác*. Đây là trần cấu trúc của SR cổ điển.

### 2.3 SR dựa trên học — ba thời kỳ

**SRCNN (Dong và cộng sự, 2014)** là mô hình SR học sâu kinh điển đầu tiên: một mạng tích chập ba lớp nhận ảnh LR đã nâng kích thước bicubic làm đầu vào và học tinh chỉnh nó dưới hàm mất mát MSE/L2. Theo tiêu chuẩn 2014, đây chưa phải mạng "sâu" — bộ lọc 5×5 và 3×3, kênh 64–32–3, vài trăm nghìn tham số. Nhưng nó thiết lập công thức cơ bản (LR → CNN → SR, tối ưu mất mát pixel, huấn luyện trên cặp kiểu DIV2K) mà mọi bài SR dựa trên CNN sau này kế thừa. Vì tối thiểu hoá mất mát theo từng pixel, SRCNN thừa hưởng hành vi hồi quy về trung bình (regression-to-the-mean): khi đối mặt với kết cấu mơ hồ, nó cho ra *trung bình* của các tái tạo HR hợp lý, mịn và dễ mờ. PSNR của nó cao nhưng chất lượng cảm nhận kém — nhìn giống như bicubic được làm sắc.

**SRGAN (Ledig và cộng sự, 2017) và ESRGAN (Wang và cộng sự, 2018)** phá vỡ kỷ luật huấn luyện bằng mất mát pixel khi thêm hai tín hiệu bổ sung: một *hàm mất mát nhận thức* tính trên bản đồ đặc trưng VGG-19 (thay vì hiệu pixel thô), và một bộ phân biệt GAN học cách phân biệt đầu ra SR với ảnh HR thực. ESRGAN tinh chỉnh SRGAN với backbone Residual-in-Residual Dense Block (RRDB), loại bỏ batch normalisation, và sử dụng bộ phân biệt *tương đối* (đánh giá "SR này có thực hơn HR kia không?" thay vì "SR này có thực không?"). Kết quả là mô hình SR đầu tiên có đầu ra thường xuyên không phân biệt được với ảnh chụp thật ở khoảng cách quan sát vừa phải — nhưng PSNR *kém hơn* SRCNN trên một số benchmark, vì mất mát GAN+nhận thức tường minh ưa tính hợp lý hơn tính trung thực pixel. Về định lượng đây là kiến trúc SR đầu tiên rõ ràng nằm phía "nhận thức" của đường cong đánh đổi.

**Real-ESRGAN (Wang và cộng sự, 2021)** giữ nguyên kiến trúc ESRGAN nhưng thay đổi triệt để phân phối huấn luyện: thay vì cặp LR bicubic, nó huấn luyện trên LR tổng hợp sinh bởi một pipeline suy giảm bậc cao (blur đa tỉ lệ, giảm kích thước, nhiễu, nén JPEG, rồi lặp lại). Do đó mô hình giống ESRGAN về kiến trúc học cách undo suy giảm *thực tế* thay vì trường hợp bicubic đồ chơi. Trên các benchmark học thuật, số liệu của Real-ESRGAN trông kém hơn ESRGAN (PSNR giảm 4 dB trên Set5 trong kết quả của chúng tôi), nhưng mô hình chưa bao giờ được huấn luyện cho điều kiện test đó — nó được thiết kế chuyên dụng cho trường hợp thực tế khi ảnh chứa mờ, nhiễu cảm biến, và lỗi nén. Sự bất tương xứng là do thiết kế, không phải hồi quy.

**SwinIR (Liang và cộng sự, 2021)** đưa backbone transformer vào SR với self-attention cửa sổ dịch chuyển (shifted-window), đạt SOTA PSNR và SSIM trên các benchmark học thuật vào năm 2021 và phục vụ như tham chiếu mạnh cho các so sánh CNN-vs-transformer hiện tại trong SR. Về kiến trúc, đây là chuỗi Residual Swin Transformer Block (RSTB) hoạt động trên đặc trưng LR được nhúng patch, theo sau là một bộ upsampler pixel-shuffle. Biến thể "classical SR" chúng tôi dùng ở đây được huấn luyện trên DIV2K với LR bicubic — cùng phân phối huấn luyện với ESRGAN — nên các số liệu của nó trong §5 trực tiếp so sánh được. SwinIR nằm *giữa* SRCNN và ESRGAN trên mặt phẳng nhận thức–méo: huấn luyện với mất mát L1 (không phải GAN), nó ưa độ trung thực méo, nhưng dung lượng mô hình chặt chẽ lớn hơn SRCNN cho phép nó tạo đầu ra sắc nét hơn rõ rệt so với bất kỳ baseline CNN mất mát pixel nào.

### 2.4 Đánh đổi nhận thức–méo

Blau và Michaeli (2018) chứng minh rằng hai chế độ đánh giá dùng trong SR — *méo* (SR gần với tham chiếu HR thế nào, đo bởi PSNR/SSIM chẳng hạn) và *nhận thức* (SR không phân biệt được với ảnh tự nhiên thế nào, đo bởi độ tin cậy của bộ phân biệt GAN hoặc LPIPS) — không thể đồng thời tối ưu hoá vượt một ngưỡng nhất định. Cụ thể, với bất kỳ thuật toán SR nào, vẽ mất mát méo và mất mát nhận thức trong hình vuông đơn vị sẽ vạch ra một *đường cong đánh đổi* với bên trong không thể đạt tới: khi đẩy nhận thức thấp hơn (tốt hơn) bạn phải đẩy méo cao hơn (tệ hơn), và ngược lại. Các hàm mất mát khác nhau di chuyển một phương pháp đến các điểm khác nhau trên đường cong này, nhưng không phương pháp nào có thể phá vỡ nó.

Trực giác đơn giản: tối thiểu hoá MSE cho ra kỳ vọng có điều kiện của posterior HR cho trước quan sát LR, mà với bất kỳ suy giảm không tầm thường nào sẽ là một ảnh *mờ* — trung bình của nhiều tái tạo HR hợp lý. Tạo ra một đầu ra sắc nét giống ảnh tự nhiên đòi hỏi cam kết một *mẫu HR cụ thể* từ posterior, mà sẽ không khớp với chi tiết pixel của ground truth và do đó có MSE cao hơn.

Đánh đổi này là chỗ neo lý thuyết của báo cáo. Các kết quả định lượng (§5) tốt nhất được đọc như các vết thực nghiệm của đường cong: SRCNN và các bộ nội suy cổ điển nằm gần đầu méo-thấp, ESRGAN nằm gần đầu nhận thức-thấp, và không phương pháp SR nào trong các thí nghiệm chúng tôi thống trị đồng thời trên cả hai trục.

### 2.5 Các chỉ số

**PSNR.** Tỉ lệ tín hiệu trên nhiễu đỉnh, đơn vị decibel:
```
PSNR(SR, HR) = 20 log₁₀(255) − 10 log₁₀(MSE(SR, HR))
```
trong đó MSE được tính trên kênh Y của phân tách YCbCr (BT.601) của cả hai ảnh, sau khi cắt biên `scale` pixel mỗi cạnh (`shared/metrics.py:122`). Cao hơn là tốt hơn. Tương quan chặt với MSE — chỉ số *méo*.

**SSIM (Wang và cộng sự, 2004).** Độ tương đồng cấu trúc, tính với cửa sổ Gaussian 11×11 (`σ = 1.5`), hằng số `K₁ = 0.01`, `K₂ = 0.03`, `data_range = 255`, trên kênh Y sau cắt biên giống nhau (`shared/metrics.py:151`). Miền giá trị `[-1, 1]`; cao hơn là tốt hơn. Bắt được độ sáng, độ tương phản, và tương quan cấu trúc. Vẫn về bản chất là chỉ số méo — tương quan tốt với PSNR trong thực hành.

**LPIPS (Zhang và cộng sự, 2018).** Learned Perceptual Image Patch Similarity: đưa cả hai ảnh qua một bộ phân loại đã huấn luyện (AlexNet ở đây), tính khoảng cách L2 giữa các bản đồ đặc trưng ở nhiều lớp, có trọng số bởi một scaling theo kênh học được khớp với phán đoán tương đồng của con người. Chúng tôi dùng AlexNet với đầu vào RGB chuẩn hoá về `[-1, 1]` (`shared/metrics.py:178`). Miền giá trị thường `[0, 1]`; thấp hơn là tốt hơn. Mặc dù mang nhãn "chỉ số học được", LPIPS là proxy mạnh nhất hiện có cho phán đoán nhận thức của con người trên ảnh tự nhiên — và nó bất đồng có hệ thống với PSNR cho các đầu ra SR dựa trên GAN, đó chính xác là điều làm nó hữu ích ở đây.

Chúng tôi tính cả ba trên mỗi bộ ba (phương pháp, tập, ảnh) và báo cáo trung bình theo từng tập; bảng đầy đủ theo ảnh có trong Phụ lục A.

---

## 3. Phương pháp luận

### 3.1 Pipeline suy giảm

Chúng tôi định nghĩa hai pipeline suy giảm có tên (`shared/degrade.py`), một cho mỗi chế độ thực nghiệm:

**Bicubic học thuật** (`academic_bicubic`). Ảnh HR được crop ở giữa sao cho kích thước là bội của `s = 4`, sau đó giảm kích thước theo hệ số `s` dùng nhân bicubic của PIL (Keys, 1981, `a = -0.5`). Cái này khớp với cách sinh LR dùng cho các file `LR_bicubic_X4` của DIV2K và cho các file LR đi kèm trong Set5/Set14/BSD100/Urban100, sai khác dưới 0.1 dB giữa bicubic PIL và `imresize` MATLAB là không đáng kể cho so sánh của chúng tôi.

**Thực tế** (`realworld`, định nghĩa trong `RealWorldDegrader`). HR là:
1. Làm mờ Gaussian với `σ = 1.5` (mô phỏng lấy nét sai của ống kính);
2. Giảm kích thước bicubic theo hệ số 4 (mô phỏng lấy mẫu cảm biến);
3. Cộng nhiễu Gaussian với `σ = 5.0/255` (mô phỏng nhiễu cảm biến);
4. Nén JPEG ở chất lượng 70 (mô phỏng nén truyền tải).

Cả hai pipeline đều tất định cho trước một seed. Chúng tôi dùng `academic_bicubic` ở mọi chỗ trừ §6 (thí nghiệm bất tương xứng), nơi cả hai được so sánh đối đầu.

So sánh pipeline-bất-tương-xứng *không* phải so sánh công bằng: một mô hình huấn luyện cho `academic_bicubic` không thể kỳ vọng xử lý đầu vào `realworld` mà không huấn luyện lại. Thí nghiệm của chúng tôi khai thác điều này — chúng tôi cố tình bất tương xứng để *đo* sự dễ gãy, không phải để khẳng định một trong hai mô hình "tệ hơn".

### 3.2 Kỷ luật chia tập dữ liệu

Lỗi phương pháp luận phổ biến nhất trong các dự án SR là *rò rỉ tập test*: tinh chỉnh siêu tham số hoặc chọn checkpoint dựa trên chính các tập benchmark sau đó dùng để báo cáo số liệu. Chúng tôi giữ ba vai trò rời nhau, mỗi cái có một nguồn riêng:

| Split | Nguồn               | Số lượng | Đụng đến khi                                          |
|-------|---------------------|----------|--------------------------------------------------------|
| train | DIV2K train         | 800      | mỗi epoch huấn luyện                                  |
| val   | DIV2K valid         | 100      | chọn mô hình, chọn siêu tham số, early stop           |
| test  | Set5, Set14, BSD100, Urban100 | 5 / 14 / 100 / 100 | *chỉ benchmark cuối cùng* |

Bốn tập benchmark được *đụng vào một lần duy nhất* trong toàn pipeline, ở cuối quá trình huấn luyện, để sinh các con số trong registry và báo cáo. Không có checkpoint nào được chọn, không có siêu tham số nào được tinh chỉnh, không có quyết định early-stopping nào được đưa ra bằng cách nhìn vào điểm của chúng. Kiểm định được thực hiện độc quyền trên 100 ảnh của tập DIV2K valid, mà chúng tôi gọi là `val/` trong repository.

Các phương pháp cổ điển không huấn luyện, nên không có cơ hội rò rỉ. Chúng tôi vẫn báo cáo chúng trên cùng các tập test để so sánh tương đương (apples-to-apples).

### 3.3 Quy ước tính chỉ số

Theo quy ước của mọi bài báo SR chuẩn (xem §2.5 và `shared/metrics.py`):

- Mọi chỉ số được tính trên kênh Y của YCbCr (BT.601), không phải RGB. `rgb_to_y` (dòng 64) hiện thực các hệ số BT.601 `Y = (65.738·R + 129.057·G + 25.064·B) / 256 + 16`. Tính PSNR hoặc SSIM trong RGB sẽ cho con số khác và thấp hơn, và phá vỡ tính so sánh được với các bảng đã công bố.
- Cả hai ảnh được cắt biên `scale = 4` pixel trước khi tính điểm. Lỗi cạnh ngược lại sẽ thống trị MSE trên các ảnh nhỏ.
- LPIPS dùng gói Python `lpips` với backbone AlexNet, đầu vào chuẩn hoá về `[-1, 1]` và được gói resize nội bộ về 64×64. Wrapper của chúng tôi (`lpips_dist`, dòng 178) khoan dung sự bất khớp shape dưới-`scale` giữa SR và HR (do các ảnh HR có kích thước không chia hết cho 4) bằng cách crop từ góc trên-trái về hình chữ nhật chung.
- Các con số trong báo cáo là trung bình trên mỗi tập của tập test, tính ở tỉ lệ ×4.

### 3.4 Giao thức đánh giá

Với mỗi tập test `T = {(LR_i, HR_i)}`:

1. File LR đi kèm tập test là đầu vào mô hình (chúng tôi *không* sinh lại LR từ HR cho benchmark chính — chúng tôi dùng các file chính thức để PSNR của chúng tôi khớp với số liệu đã công bố).
2. Mỗi phương pháp sinh ra SR_i.
3. PSNR, SSIM, LPIPS được tính trên mỗi cặp `(SR_i, HR_i)` như định nghĩa ở trên.
4. Chúng tôi báo cáo trung bình số học trên các ảnh trong tập.

Cho các lưới định tính (§5.4) chúng tôi thêm crop một vùng đại diện từ mỗi đầu ra SR và xếp các phương pháp cạnh nhau để so sánh trực quan; script là `scripts/make_grids.py`.

Cho thí nghiệm bất tương xứng suy giảm (§6) chúng tôi sinh LR từ HR qua cả hai pipeline và chấm điểm mỗi mô hình trên cả hai, trên Set5 (`scripts/degradation_mismatch.py`).

---

## 4. Hiện thực

### 4.1 Kiến trúc pipeline

Codebase được chia thành ba thư mục cấp cao với trách nhiệm không chồng lấp (Hình 1):

```
super-res/
├── shared/             # mọi thứ dùng — nguồn sự thật duy nhất
│   ├── degrade.py        pipeline suy giảm
│   ├── datasets.py       loader DIV2K + benchmark
│   ├── metrics.py        PSNR / SSIM / LPIPS (kênh Y, cắt biên)
│   └── viz.py            sinh lưới định tính
├── classic/            # PHẦN 1 — không huấn luyện, tất định
│   ├── bicubic.py
│   ├── interp.py         nearest / bilinear / lanczos
│   └── run_classic.py
└── deeplearning/       # PHẦN 2 — huấn luyện, có version
    ├── models/{srcnn,esrgan}.py
    ├── registry.py       registry version
    ├── train.py          → sinh ra một vN bất biến MỚI mỗi lần chạy
    └── infer.py          → mặc định = version mới nhất
```

Sự chia tách cứng là có chủ ý. Phương pháp cổ điển là hàm tất định của đầu vào LR — không có trạng thái cần quản lý, không có huấn luyện cần tái lập. Phương pháp học sâu mang checkpoint, config, và giả định suy giảm "nướng" vào trọng số; chúng cần versioning và xuất xứ. Ép chúng qua cùng bề mặt đánh giá `shared/` giữ cho so sánh công bằng.

![**Hình 1.** Kiến trúc pipeline. Cột giữa (`shared/`) chứa nguồn sự thật duy nhất cho suy giảm, dataset, và chỉ số; mọi phương pháp bên trái (`classic/`) và bên phải (`deeplearning/`) đều tiêu thụ nó. Hàng dưới cùng (`eval.py`) là benchmark apples-to-apples mà mọi phương pháp đi qua.](figures/F1_architecture.png)

### 4.2 Versioning mô hình — quy tắc

Mọi lần huấn luyện sinh ra một *version bất biến mới*. Version là theo mô hình và tự tăng (`srcnn/v1`, `srcnn/v2`, `esrgan/v1`, …). Một thư mục version bị đóng băng sau khi được ghi và chứa:

- `weights.pth` — checkpoint;
- `config.yaml` — bản đóng băng của cấu hình huấn luyện chính xác;
- `metrics.json` — điểm theo từng tập benchmark (PSNR/SSIM/LPIPS ở tỉ lệ ×4);
- `train.log` — log huấn luyện;
- `meta.json` — ngày, git commit, scale, tập huấn luyện, số epoch, seed, ghi chú.

Nguồn sự thật duy nhất cho "version nào là hiện tại" là `registry.json` ở gốc repository. Mỗi mô hình có một con trỏ `latest` và một từ điển của mọi version tồn tại. `deeplearning/registry.py:97` (`new_run`) đặt chỗ ô version kế tiếp ở *đầu* lần huấn luyện; `register_version` (dòng 118) ghi entry cuối ở cuối. Mọi công cụ xuôi dòng — `infer.py`, `eval.py`, `app.py` — đều phân giải về `registry.json[model].latest` mặc định. Promote và rollback bằng cách sửa `latest`; các thư mục version tự thân không bao giờ bị thay đổi.

Quy tắc này ngăn chế độ thất bại đau nhất trong nghiên cứu SR: báo cáo một con số mà checkpoint sau đó không thể tái lập vì ai đó đã huấn luyện đè lên.

### 4.3 Công thức huấn luyện SRCNN

SRCNN chúng tôi báo cáo (`srcnn@v2`) được huấn luyện từ đầu trên DIV2K train (800 ảnh) trong 10 epoch trên CPU. Cấu hình (`deeplearning/configs/srcnn.yaml`): mất mát MSE, optimizer Adam ở `lr = 1e-4` với cosine decay, batch size 16, crop HR ngẫu nhiên 96×96, lật ngang ngẫu nhiên và xoay 90°. PSNR kiểm định được theo dõi trên DIV2K valid (100 ảnh) sau mỗi epoch; epoch tốt nhất trên val được đăng ký thành `v2`. Công thức này ngắn hơn bài báo gốc hai bậc độ lớn (huấn luyện ~10⁸ vòng lặp trên patch ImageNet); chúng tôi thừa nhận trong §7.4 rằng SRCNN của chúng tôi do đó yếu hơn một bản đã huấn luyện đầy đủ. Script huấn luyện ở `deeplearning/train.py`.

### 4.4 Đăng ký checkpoint đã huấn luyện sẵn

ESRGAN và Real-ESRGAN *không* được huấn luyện lại; chúng tôi đăng ký các checkpoint pretrained chính thức vào registry để chúng nằm cạnh SRCNN trên cùng bề mặt đánh giá (`scripts/register_esrgan_pretrained.py`). Hai chi tiết thực tế:

- **Đổi tên khoá kế thừa (legacy).** Checkpoint ESRGAN chính thức (`RRDB_ESRGAN_x4.pth`, Wang và cộng sự, 2018) có trước quy ước đặt tên của BasicSR — các khoá của nó dùng tên như `RRDB_trunk` và `upconv`. Chúng tôi đổi tên chúng thành `body` và `upsample` của BasicSR trước khi load (`deeplearning/models/esrgan.py:48`, `_convert_legacy_xinntao_keys`). Checkpoint của Real-ESRGAN đã dùng quy ước BasicSR.
- **Kiến trúc chia sẻ.** Real-ESRGAN dùng cùng kiến trúc RRDBNet như ESRGAN; chỉ dữ liệu huấn luyện và pipeline suy giảm khác. Loader của chúng tôi (`deeplearning/infer.py`) phát hiện tên mô hình và định tuyến cả hai qua cùng factory `build_esrgan(num_block=23, num_feat=64)`.

Các version đã đăng ký xuất hiện trong `registry.json` như `esrgan/v1` và `realesrgan/v1`, với trường `pretrained_from` trỏ tới checkpoint nguồn để truy nguyên.

---

## 5. Kết quả thực nghiệm

### 5.1 Benchmark đầu trang

Bảng 1 báo cáo PSNR (dB), SSIM và LPIPS cho mọi cặp (phương pháp, tập) ở tỉ lệ ×4. Mọi con số là trung bình theo tập của các ảnh test, tính theo quy ước kênh Y + cắt biên từ §3.3.

**Bảng 1.** Benchmark định lượng, cả tám phương pháp × tất cả các tập × tất cả các chỉ số. **In đậm** đánh dấu điểm tốt nhất theo mỗi tập theo mỗi chỉ số.

| phương pháp   | Set5 PSNR↑   | Set5 SSIM↑  | Set5 LPIPS↓ | Set14 PSNR↑ | Set14 SSIM↑ | Set14 LPIPS↓ | BSD100 PSNR↑ | BSD100 SSIM↑ | BSD100 LPIPS↓ | Urban100 PSNR↑ | Urban100 SSIM↑ | Urban100 LPIPS↓ |
|---------------|--------------|-------------|-------------|-------------|-------------|--------------|--------------|--------------|---------------|----------------|----------------|-----------------|
| nearest       | 26.26        | 0.7380      | 0.3965      | 24.44       | 0.6424      | 0.4071       | 24.73        | 0.6190       | 0.4731        | 22.17          | 0.6160         | 0.4113          |
| bilinear      | 27.56        | 0.7894      | 0.3487      | 25.23       | 0.6706      | 0.4470       | 25.26        | 0.6380       | 0.5330        | 22.69          | 0.6352         | 0.4772          |
| bicubic       | 28.43        | 0.8111      | 0.3397      | 25.70       | 0.6909      | 0.4403       | 25.58        | 0.6572       | 0.5255        | 23.14          | 0.6580         | 0.4728          |
| lanczos       | 28.81        | 0.8181      | 0.3436      | 25.88       | 0.6980      | 0.4449       | 25.70        | 0.6642       | 0.5334        | 23.32          | 0.6653         | 0.4721          |
| srcnn@v2      | 28.97        | 0.8236      | 0.3233      | 25.94       | 0.7067      | 0.4375       | 25.76        | 0.6757       | 0.5162        | 23.50          | 0.6785         | 0.4541          |
| swinir@v1     | **32.76**    | **0.9021**  | 0.1687      | **27.60**   | **0.7581**  | 0.2723       | **26.39**    | **0.7173**   | 0.3616        | **27.08**      | **0.8166**     | 0.1927          |
| esrgan@v1     | 30.50        | 0.8523      | **0.0752**  | 25.44       | 0.6722      | **0.1361**   | 24.44        | 0.6278       | **0.1653**    | 24.36          | 0.7332         | **0.1231**      |
| realesrgan@v1 | 26.62        | 0.8068      | 0.1693      | 24.73       | 0.6729      | 0.2375       | 24.22        | 0.6289       | 0.2841        | 22.67          | 0.6856         | 0.2140          |

Bảng phân chia gọn ghẽ thành hai nửa. **SwinIR thắng mọi ô méo (8/12 — tất cả PSNR và tất cả SSIM); ESRGAN thắng mọi ô nhận thức (4/12 — tất cả LPIPS).** Đây là các phương pháp khác nhau; không cái nào thống trị cái còn lại. Ba mẫu hình chi phối phần còn lại của thảo luận:

1. **Có một người thắng PSNR/SSIM toàn cục duy nhất và một người thắng LPIPS toàn cục duy nhất — và chúng không phải cùng một mô hình.** Huấn luyện mất mát pixel của SwinIR đẩy nó về kỳ vọng có điều kiện của posterior HR, chính là điều PSNR thưởng; mất mát GAN+nhận thức của ESRGAN đẩy nó về phía manifold ảnh tự nhiên, chính là điều LPIPS thưởng. Đánh đổi không tinh tế ở đây — nó là tiêu đề của toàn bộ benchmark.
2. **SRCNN thắng bicubic trên mọi chỉ số × mọi tập**, nhưng không bao giờ thắng tuyệt đối — SwinIR thống trị nghiêm ngặt nó về méo và ESRGAN/Real-ESRGAN thống trị nghiêm ngặt về nhận thức. SRCNN là chứng minh-khái-niệm cho "CNN nông thắng cổ điển"; SwinIR và ESRGAN là minh chứng cho điều một mô hình sâu 100× hoặc nặng tính toán 1000× có thể làm *trong các mục tiêu tương ứng*.
3. **Bicubic, baseline mặc định, thắng không có ô nào** nhưng vẫn cạnh tranh PSNR ở mọi nơi — và thắng tuyệt đối PSNR của ESRGAN trên Set14 và BSD100. Trực giác "mới hơn là tốt hơn" thất bại nặng nề ở phía mất mát pixel, đúng khi bạn bỏ qua mất mát mà mô hình mới hơn thực sự được huấn luyện để tối ưu.

### 5.2 Bình luận theo từng tập

**Set5** (5 ảnh, nội dung mịn). SwinIR lấy PSNR (32.76 dB, +2.26 dB so với 30.50 của ESRGAN) và SSIM (0.9021); ESRGAN lấy LPIPS (0.075, tốt hơn SwinIR 2.2×). Khoảng cách giữa SwinIR và ESRGAN trên mỗi trục lớn theo *cả hai* hướng — chúng rõ ràng ở các điểm khác nhau trên đường cong. Trong các phương pháp cũ hơn, SRCNN và bicubic xếp cụm gần đầu méo với LPIPS ~0.32–0.34; Real-ESRGAN nằm giữa cụm các thoả hiệp không thoả mãn (không thắng chỉ số nào, không thua chỉ số nào quá tệ).

**Set14** (14 ảnh, nội dung pha trộn). Đánh đổi cắn công khai: SwinIR thắng PSNR (27.60 dB) và SSIM (0.7581), nhưng ESRGAN thắng LPIPS gấp 2× (0.136 so với 0.272 của SwinIR). Bicubic ở 25.70 dB vẫn thắng ESRGAN ở 25.44 dB về PSNR — nghĩa là mô hình GAN sâu *kém hơn* bicubic ngây thơ theo chỉ số méo trên tập này. Bất kỳ ai đọc bảng chỉ-có-PSNR sẽ kết luận "bicubic > ESRGAN" và triển khai hệ sai, trong khi bất kỳ ai đọc bảng chỉ-có-LPIPS sẽ kết luận "bicubic không dùng được" và triển khai một hệ tốt-cảm-nhận-hơn nhưng tệ-pixel-hơn. Cả hai kết luận đều đúng, và chúng mâu thuẫn — đó là toàn bộ vấn đề.

**BSD100** (100 patch ảnh tự nhiên). Cùng mẫu hình, rõ rệt hơn vì kết cấu tự nhiên của BSD100 (cỏ, nước, tán lá) chính xác là nơi MSE pixel mơ hồ nhất và các chỉ số nhận thức có ý nghĩa nhất. PSNR SwinIR (26.39) cao hơn ESRGAN 1.95 dB (24.44); LPIPS ESRGAN (0.165) tốt hơn SwinIR (0.362) 2.2×. Bicubic vượt ESRGAN về PSNR 1.1 dB. Phương pháp "tốt nhất" phụ thuộc hoàn toàn vào ý nghĩa "tốt nhất".

**Urban100** (100 ảnh toà nhà với cấu trúc lặp mạnh). Khoảng cách dẫn đầu PSNR của SwinIR mở rộng đến +2.72 dB so với ESRGAN (27.08 so với 24.36) một cách ấn tượng. SwinIR cũng thắng SSIM 11 điểm (0.8166 so với 0.7332). ESRGAN vẫn lấy LPIPS (0.1231 so với 0.193 của SwinIR) nhưng biên hẹp hơn (1.6×) so với nội dung mịn hơn — vì cấu trúc lặp của Urban100 là một trong những chế độ hiếm mà trích xuất đặc trưng dựa trên attention (SwinIR) và huấn luyện đối kháng (ESRGAN) đều thưởng các tái tạo tương tự, nên các phương pháp đồng thuận nhiều hơn.

Bài học chung từ bốn tập này: với SwinIR được thêm vào, câu hỏi "phương pháp nào thắng" giờ có câu trả lời gọn — *mọi chỉ số méo đều do SwinIR thắng, mọi chỉ số nhận thức đều do ESRGAN thắng.* Các phương pháp chiếm các vùng ổn định, không chồng lấp trên mặt phẳng nhận thức–méo bất kể thống kê nội dung. Đánh đổi là vững vàng, không dễ gãy.

### 5.3 Mặt phẳng nhận thức–méo

Hình 2 vẽ mọi cặp (phương pháp, tập) trong mặt phẳng (PSNR, LPIPS). Các điểm về phía góc trên-phải (PSNR cao, LPIPS thấp — nhớ là trục y bị đảo nên "trên = nhận thức tốt hơn") sẽ thống trị mọi phương pháp trên cả hai chỉ số; không có điểm nào ở đó. Thay vào đó, các điểm vạch ra một "biên giới" đường chéo xấp xỉ từ cụm GAN (trên-trái: nhận thức tốt nhất, méo trung bình) qua vị trí trung gian của SwinIR đến cụm cổ-điển-và-SRCNN (dưới-phải: méo tốt nhất, nhận thức tệ nhất). Đây là đánh đổi nhận thức–méo trong dữ liệu của chúng tôi.

![**Hình 2.** Mặt phẳng nhận thức–méo. Mỗi cặp (phương pháp, tập) là một điểm. Ba vùng riêng biệt có thể thấy: cụm cổ điển/SRCNN (chất lượng LPIPS thấp, PSNR cao), cụm dựa trên GAN (chất lượng LPIPS cao, PSNR thấp hơn), và SwinIR nằm *giữa* hai cái — đẩy biên méo xa hơn về phải so với bất kỳ phương pháp nào khác nhưng chưa vượt vào vùng nhận thức mà các phương pháp GAN chiếm.](figures/F2_perception_distortion.png)

Bốn quan sát từ hình này:

1. **Có ba cụm, không phải hai.** Thêm SwinIR chia biểu đồ trước đây có hai cực. SwinIR nằm ở cực phải của trục méo (PSNR 27–33 dB qua các tập) với giá trị nhận thức trung bình (LPIPS 0.17–0.36). Cụm GAN nằm ở cực nhận thức (LPIPS 0.07–0.28) với PSNR trung bình (24–30 dB). SRCNN và các phương pháp cổ điển nằm ở đầu ưa méo nhưng với nhận thức tệ hơn nhiều (LPIPS 0.32–0.53).
2. **Không phương pháp nào bắc cầu khoảng trống.** Bên trong đường cong — PSNR cao *và* LPIPS thấp đồng thời — vẫn trống. Điều này nhất quán với kết quả lý thuyết của Blau và Michaeli: bên trong đường cong không đạt được vượt một biên nhất định.
3. **SwinIR đẩy biên méo xa hơn bất kỳ phương pháp trước đó nào**, nhưng làm vậy bằng cách chấp nhận LPIPS tệ hơn ESRGAN 2–3×. Đây không phải cải thiện miễn phí; đó là một điểm khác trên cùng đường cong.
4. **Nearest-neighbour bất thường trong cụm cổ điển** — PSNR tệ nhưng LPIPS tốt hơn bilinear, bicubic, hoặc lanczos trên hai tập. Các pixel sai sắc nét được chỉ số nhận thức học được đánh giá cao hơn các pixel đúng mịn. Một kiểm tra hợp lý hữu ích về điều LPIPS thực sự thưởng.

### 5.4 So sánh định tính

Lưới trực quan theo ảnh cho mọi tập test được ghép thành Hình 4. Mỗi hàng là một ảnh đại diện từ một tập; bảy cột là bicubic, lanczos, srcnn@v2, swinir@v1, esrgan@v1, realesrgan@v1, HR ground truth. Thứ tự cột theo đường cong nhận thức–méo từ trái (cổ điển bảo thủ pixel) qua giữa (CNN mất mát pixel và transformer) đến phải (GAN-based nhận thức). Lưới đầy đủ độ phân giải theo từng tập cũng có sẵn riêng lẻ trong `results/grids/`.

![**Hình 4.** So sánh định tính qua cả 7 phương pháp × 4 tập test. Set5 (trên cùng) mịn và dễ tha thứ; Urban100 (dưới cùng) là khó nhất, với cấu trúc tần số cao lặp lại. Đầu ra của SwinIR sắc nét hơn rõ rệt so với SRCNN và các cột cổ điển trong khi gần ground truth HR hơn so với các phương pháp GAN; ESRGAN và Real-ESRGAN nhìn nhận thức sắc nét hơn nhưng cam kết các hiện thực kết cấu cụ thể có thể chệch khỏi tham chiếu.](figures/F4_qualitative_grid.png)

Bốn điểm rút ra từ việc quan sát các lưới mà con số không bộc lộ:

- **Đầu ra của SwinIR trông giống "điều mà SRCNN đang cố trở thành."** Biên sắc nét hơn SRCNN, không có ảo giác kết cấu kiểu GAN, mịn ở vùng phẳng, sắc trên các biên thực. Đây là chữ ký trực quan của một mô hình mất mát pixel dung lượng cao — tái tạo kỳ vọng có điều kiện cuối cùng đã được đẩy vượt nơi các CNN nông có thể đạt tới.
- **ESRGAN đôi khi ảo giác.** Trên gạch xây của Urban100, tái tạo GAN sắc nét hơn ground truth HR ở vài chỗ — thêm kết cấu hợp lý nhưng bịa. Đây là vấn đề "trung thực về tính bất định" từ §1.3: một phương pháp SR tự tin bịa chi tiết là nguy hiểm trong bất kỳ bối cảnh pháp y nào.
- **Real-ESRGAN mịn hơn ESRGAN** trên LR học thuật. Được huấn luyện trên suy giảm tổng hợp khắc nghiệt hơn, nó diễn dịch LR bicubic sạch như "đã khá tốt" và bảo thủ — sinh ra đầu ra trực quan gần bicubic hơn ESRGAN. Đây là nguồn của PSNR/LPIPS tệ của nó trên các benchmark học thuật.
- **SRCNN trông giống bicubic được làm sắc.** Khoảng cách trực quan giữa SRCNN và bicubic là thật nhưng vừa phải; khoảng cách giữa hai cái đó và SwinIR là biên mất-mát-pixel hiện đại, và khoảng cách xa hơn đến ESRGAN là biên nhận thức. Bốn cột cùng nhau vạch ra câu chuyện "điều một thập kỷ nghiên cứu SR đã mang lại".

### 5.5 Độ trễ và tham số

Chi phí tính toán không đối xứng qua các phương pháp này. Hình 3 vẽ LPIPS trung bình (trung bình trên bốn tập test) so với độ trễ suy luận CPU đo được ở LR 64×64 (p50, đầu ra SR 256×256) trên một luồng đơn:

![**Hình 3.** Chi phí so với chất lượng nhận thức. Trục hoành là độ trễ wall-clock theo mili-giây ở LR 64×64, p50 trên các lần chạy lặp, CPU đơn luồng (thang log). Trục tung là LPIPS trung bình qua bốn tập test. ESRGAN mua LPIPS tốt hơn SwinIR ~3× với chi phí thấp hơn một chút; giá trị của SwinIR nằm ở trục *méo*, không thấy ở đây.](figures/F3_cost_vs_quality.png)

Các con số quan trọng (`results/profile.csv`, LR 64×64 → SR 256×256, p50 trên 8 lần chạy, CPU đơn luồng):

| phương pháp   | tham số | độ trễ p50 | thông lượng | hệ số so với bicubic |
|---------------|---------|------------|-------------|----------------------|
| bicubic       | 0       | 0.48 ms    | 2098 img/s  | 1×                   |
| lanczos       | 0       | 0.64 ms    | 1552 img/s  | 1.3×                 |
| srcnn@v2      | 0.02 M  | 32.1 ms    | 31.2 img/s  | ~67×                 |
| esrgan@v1     | 16.7 M  | 1072 ms    | 0.9 img/s   | ~2230×               |
| realesrgan@v1 | 16.7 M  | 920 ms     | 1.1 img/s   | ~1910×               |
| swinir@v1     | 11.9 M  | 1547 ms    | 0.65 img/s  | **~3220×**           |

SRCNN chiếm một vùng trung gian hữu ích: nó tốn ~67× bicubic nhưng vẫn thời gian thực trên một luồng CPU đơn (31 img/s), với LPIPS ~0.43 nằm cạnh cổ điển về chất lượng nhận thức nhưng có tỉ lệ PSNR-trên-mỗi-mili-giây tốt nhất của bất kỳ phương pháp học sâu nào. Các phương pháp GAN (ESRGAN, Real-ESRGAN) nằm ở ~2000× bicubic với 0.9–1.1 img/s. **SwinIR là phương pháp đắt nhất** trong dàn của chúng tôi — backbone Swin Transformer 6 lớp của nó nặng tính toán hơn 23-block RRDB của ESRGAN dù có ít tham số hơn (11.9 M so với 16.7 M); attention scale khác với tích chập, đặc biệt khi không có GPU. Ở LR 128×128 (đầu ra SR 512×512) SwinIR mất 6.2 *giây* mỗi ảnh trên CPU; ngay cả trên GPU tầm trung chúng tôi mong đợi tăng tốc 30–100×, đưa nó về khoảng 60–200 ms — vẫn 10²–10³× nhiều tính toán hơn bicubic.

Câu chuyện chi phí-vs-chất-lượng do đó là: **về nhận thức, ESRGAN là deal $/LPIPS tốt nhất — cùng bậc độ lớn chi phí như SwinIR nhưng LPIPS tốt hơn 2×. Về méo, SwinIR là cách duy nhất đạt được nhiều hơn +0.5 dB PSNR so với SRCNN ở bất kỳ chi phí nào** — và cải thiện đó tốn thêm 40–50× tính toán so với SRCNN. Không có SwinIR rẻ.

Điều này có ý nghĩa gì cho triển khai được nói ở §7.3.

---

## 6. Thí nghiệm bất tương xứng suy giảm

### 6.1 Thiết lập

Benchmark đầu trang ở §5 dùng các file LR đi kèm Set5/Set14/BSD100/Urban100 — tất cả sinh bởi giảm kích thước bicubic học thuật. Đây là suy giảm mà ESRGAN được huấn luyện trên đó nhưng *không* phải suy giảm Real-ESRGAN được huấn luyện. Báo cáo các con số kém của Real-ESRGAN trên các tập này mà không kèm điều kiện sẽ gây hiểu nhầm; mô hình đang được test trên một chế độ nó không được thiết kế cho.

Để làm rõ điều này, chúng tôi chạy một thí nghiệm bất tương xứng có kiểm soát. Từ HR Set5 chúng tôi sinh LR qua *cả hai* pipeline (học thuật và thực tế, §3.1), sau đó chấm điểm mọi mô hình trên cả hai LR. Script là `scripts/degradation_mismatch.py`; kết quả ở `results/degradation_mismatch.csv`.

### 6.2 Kết quả

![**Hình 5.** Bất tương xứng suy giảm trên Set5. Trái: PSNR (cao = tốt). Phải: LPIPS (thấp = tốt). Cột xanh dương là LR bicubic học thuật; cột đỏ là LR thực tế (blur + giảm kích thước + nhiễu + JPEG). Điểm nhận thức của mọi phương pháp (panel phải) sụp đổ 2–5× khi chuyển từ suy giảm huấn luyện sang cái còn lại — nhưng *hướng* sụp đổ phụ thuộc vào mô hình nào.](figures/F5_degradation_mismatch.png)

Bảng số (`results/degradation_mismatch.md`):

| suy giảm           | phương pháp   | PSNR↑ | SSIM↑  | LPIPS↓ |
|--------------------|---------------|-------|--------|--------|
| academic_bicubic   | bicubic       | 28.43 | 0.8111 | 0.3397 |
| academic_bicubic   | esrgan@v1     | 30.50 | 0.8523 | **0.0752** |
| academic_bicubic   | realesrgan@v1 | 26.62 | 0.8068 | 0.1693 |
| realworld          | bicubic       | 26.32 | 0.7246 | 0.5250 |
| realworld          | esrgan@v1     | 26.07 | 0.6835 | 0.3653 |
| realworld          | realesrgan@v1 | 25.33 | **0.7502** | **0.2268** |

Hai mẫu hình:

- **Trên LR học thuật, LPIPS của ESRGAN (0.075) tốt hơn Real-ESRGAN (0.169) 2.3×.** Mô hình "mới hơn" là cái tệ hơn — do thiết kế, vì test học thuật là suy giảm Real-ESRGAN cụ thể *không* được huấn luyện trên.
- **Trên LR thực tế, xếp hạng lật: LPIPS của Real-ESRGAN (0.227) tốt hơn ESRGAN (0.365) 1.6×.** Mô hình được huấn luyện cho suy giảm thực tế thắng test thực tế, dù theo mọi con số benchmark học thuật nó là mô hình yếu hơn.

### 6.3 Hàm ý

Các con số báo cáo của một mô hình trên các benchmark chuẩn *không* phải là một phát biểu về chất lượng nội tại của mô hình — chúng là một phát biểu về việc phân phối huấn luyện của mô hình khớp tốt thế nào với suy giảm của benchmark. Cộng đồng công bố các con số ESRGAN trên các benchmark LR-bicubic vì ESRGAN được *huấn luyện* trên LR-bicubic. Các con số kém hơn của Real-ESRGAN trên cùng các benchmark là tạo tác của bất tương xứng, không phải bằng chứng rằng Real-ESRGAN là kiến trúc kém hơn.

Cho công việc thực tế điều này quan trọng theo hai cách:

- *Chọn mô hình SR triển khai chỉ từ bảng benchmark là sai lầm.* Mô hình thắng các so sánh PSNR/LPIPS đã công bố có thể là cái được huấn luyện cho điều kiện test không khớp dữ liệu đầu vào của bạn.
- *Báo cáo trên một benchmark cố định có thể trừng phạt một cách hệ thống các mô hình mạnh mẽ.* Một mô hình xử lý nhiều chế độ suy giảm chấp nhận được sẽ thua một mô hình xử lý một chế độ suy giảm cực kỳ tốt — ngay cả khi cái trước là điều bạn muốn trong sản xuất.

So sánh đúng là trên phân phối test khớp với triển khai của bạn, mà trong trường hợp của chúng tôi (đề bài khoá học) là LR-bicubic. Chúng tôi báo cáo mọi con số trong §5 trên cơ sở đó, nhưng thí nghiệm bất tương xứng là điều kiện cần được đọc cùng chúng.

---

## 7. Thảo luận

### 7.1 Tại sao bicubic thắng ESRGAN về PSNR (và đó không phải lỗi)

Trên Set14 và BSD100 trong Bảng 1, nội suy bicubic có PSNR cao hơn ESRGAN — 25.70 so với 25.44 dB trên Set14, 25.58 so với 24.44 dB trên BSD100. Cách đọc ngây thơ kết quả này là "baseline 2014 đánh bại GAN 2018, nên GAN bị hỏng". Cách đọc này là sai, và mở gói tại sao là điểm sư phạm trung tâm của báo cáo này.

PSNR đo khoảng cách mức pixel đến ground truth HR. Tối thiểu hoá MSE sinh ra *kỳ vọng có điều kiện* của các tái tạo HR hợp lý cho trước quan sát LR. Kỳ vọng có điều kiện của nhiều kết cấu thực tế sắc nét là một ảnh *mịn* — chính xác điều bicubic sinh ra, ít nhiều. Nên trong cuộc thi MSE đối đầu, làm-mịn-về-trung-bình thắng.

ESRGAN không tối ưu MSE. Nó tối ưu một tổ hợp có trọng số của (a) mất mát nhận thức VGG, (b) một mất mát đối kháng tương đối, và (c) một lượng nhỏ mất mát pixel L1 cho ổn định. Mất mát đối kháng đặc biệt *đẩy ESRGAN ra khỏi kỳ vọng có điều kiện* và về phía các đầu ra nằm trên manifold ảnh tự nhiên — sắc nét, có kết cấu, hợp lý. Các đầu ra này cam kết một mẫu HR cụ thể từ posterior, mà sẽ *không* khớp với kết cấu cụ thể của ground truth, làm tăng MSE.

Đây chính xác là định lý nhận thức–méo của Blau và Michaeli đang vận hành: ESRGAN đánh đổi 1–2 dB PSNR cho cải thiện 2–3× LPIPS. SwinIR, huấn luyện với mất mát pixel L1, làm điều ngược lại — đẩy PSNR đến biên thực nghiệm (tốt nhất trong cả tám phương pháp, +2 dB so với cái không-GAN tốt thứ hai) trong khi chấp nhận LPIPS tệ hơn ESRGAN 2–3×. Hai mô hình bao đường cong đánh đổi từ hai đầu đối diện.

Bài học là luận điểm của báo cáo: *chọn chỉ số của bạn dựa trên điều bạn quan tâm, rồi chọn phương pháp dựa trên chỉ số*. PSNR là chỉ số đúng nếu use case thưởng độ trung thực pixel (ảnh y tế, dữ liệu khoa học, ảnh vệ tinh để đo đạc) — và SwinIR là tốt nhất thực nghiệm. LPIPS là chỉ số đúng nếu use case thưởng chất lượng nhận thức (nhiếp ảnh, nâng độ phân giải video, giải trí) — và ESRGAN là tốt nhất thực nghiệm. Không có phương pháp SR đơn nào tốt nhất trên cả hai, và đánh đổi là khó về mặt chứng minh.

### 7.2 SRCNN thắng bicubic, vừa phải và trên mọi chỉ số

Hàng âm thầm thoả mãn nhất của Bảng 1 là của SRCNN: nó thắng bicubic trên mọi chỉ số × mọi tập. Biên độ vừa phải — thường 0.1–0.5 dB PSNR, 0.005–0.02 SSIM, 0.01–0.04 LPIPS — nhưng nhất quán. Đây chính xác là điều một CNN nông 10 epoch huấn luyện trên DIV2K nên sinh ra: đủ dung lượng để học rằng ánh xạ LR-đến-HR không thuần là phép làm mịn, không đủ dung lượng hoặc huấn luyện để cam kết kết cấu thực tế sắc nét như ESRGAN. SRCNN cư ngụ một vùng nhỏ của mặt phẳng nhận thức–méo ngay trên bicubic — một cải thiện Pareto nhỏ trên baseline cổ điển.

Một thí nghiệm tiếp theo có ý nghĩa (ngoài phạm vi ở đây) là huấn luyện SRCNN cho ~10⁸ vòng lặp của bài báo gốc và kiểm tra xem khoảng cách có mở rộng không. Tiên nghiệm của chúng tôi (và tài liệu) là có, nhưng chỉ thêm ~0.5 dB — kiến trúc của SRCNN giới hạn chất lượng của nó từ rất lâu trước huấn luyện.

### 7.3 Mô hình nào bạn thực sự sẽ triển khai?

Câu trả lời cho "phương pháp nào tốt nhất" là "tốt nhất ở điểm gì, dưới ngân sách chi phí nào, trên loại đầu vào nào." Cho ba kịch bản triển khai hợp lý:

**Ảnh khoa học / pháp y.** Ảo giác là nguy hiểm; chỉ kỳ vọng có điều kiện là trung thực. PSNR là chỉ số đúng. **SwinIR giờ là mô hình đúng** — nó thống trị mọi ô méo trong benchmark mà không có kết cấu kiểu GAN bịa đặt. Bicubic và SRCNN vẫn là dự phòng hợp lệ khi tính toán hạn chế. Nếu chất lượng nhận thức là yêu cầu cứng *và* tính bất định phải trung thực, ưa chọn một mô hình sinh ra ước lượng bất định cùng đầu ra SR — không phương pháp nào của chúng tôi làm điều này; đây là bài toán mở.

**Nâng độ phân giải ảnh / video tiêu dùng.** Nhận thức là mục tiêu; tính chính xác pixel không liên quan (tham chiếu không tồn tại trong triển khai dù gì). LPIPS là chỉ số đúng, ESRGAN là mô hình đúng — nhưng chỉ khi LR khớp phân phối huấn luyện của nó. Cho ảnh điện thoại và video tải về (đã nén, nhiễu, mờ), ưa chọn Real-ESRGAN: các con số học thuật của nó kém hơn nhưng nó là mô hình được huấn luyện cho chế độ triển khai thực tế.

**Pipeline thời gian thực (tương tác / nhúng).** Tính toán là ràng buộc trói buộc. Ở ~2000–3000× chi phí của bicubic trên CPU, cả ESRGAN và SwinIR đều không khả thi cho SR thời gian thực mà không có GPU; ngay cả trên GPU backbone nặng attention của SwinIR là cận biên cho framerate video. Cho các ứng dụng giới hạn độ trễ, câu trả lời đúng thường là nhân cổ điển mạnh nhất (lanczos ở đây cho bicubic + ~0.2 dB ở +30% độ trễ) hoặc một CNN nhỏ như SRCNN (~32 ms mỗi ảnh trên một luồng CPU đơn), không phải SOTA hiện đại.

Thí nghiệm bất tương xứng làm điều này cụ thể: một dự án benchmark PSNR trên LR học thuật sẽ chọn SwinIR; một dự án benchmark LPIPS trên LR học thuật sẽ chọn ESRGAN; một dự án benchmark trên LR thực tế sẽ chọn Real-ESRGAN; một dự án dưới ngân sách độ trễ chặt sẽ chọn lanczos hoặc SRCNN. Bốn lựa chọn hợp lệ, bốn mô hình "tốt nhất" khác nhau — mỗi cái đều biện hộ được cho các ràng buộc của nó, không cái nào phổ quát.

### 7.4 Mối đe doạ đến tính hợp lệ

- **Set5 nhỏ.** Với chỉ 5 ảnh, trung bình theo tập có phương sai cao. Một ảnh đơn có thể di chuyển trung bình ~0.5 dB PSNR. Chúng tôi xử lý các con số Set5 như chỉ báo, không chặt chẽ thống kê, và dựa vào BSD100 (n=100) cho các mẫu hình đáng tin hơn.
- **LPIPS là chỉ số học được.** AlexNet được huấn luyện trên ImageNet, làm thiên LPIPS về nội dung ảnh-tự-nhiên. Trên nội dung tổng hợp (hoạt hình, vẽ đường, văn bản) LPIPS có thể không tương quan tốt với phán đoán của con người. Chúng tôi chỉ test trên các benchmark ảnh-tự-nhiên; các mẫu hình có thể không tổng quát hoá.
- **SRCNN huấn luyện chưa đủ.** 10 epoch trên CPU ngắn hơn bài báo gốc hai bậc độ lớn. PSNR của SRCNN của chúng tôi nằm trong khoảng đúng cho một mô hình huấn luyện ngắn nhưng bán không đúng giá điều SRCNN có thể làm với đủ tính toán. Lập luận phương pháp luận (nhận thức–méo) đứng vững; các con số tuyệt đối SRCNN nên được xử lý như biên dưới cho kiến trúc.
- **Không có test thống kê.** Chúng tôi báo cáo trung bình một seed duy nhất, không có thanh sai số, không có test ý nghĩa. Các mẫu hình chúng tôi thảo luận (khoảng cách LPIPS 3×, khoảng cách PSNR +1.5 dB) nằm hoàn toàn ngoài bất kỳ sàn nhiễu hợp lý nào, nhưng một nghiên cứu chặt chẽ hơn sẽ tái lập với nhiều seed và báo cáo khoảng tin cậy.
- **Một tỉ lệ duy nhất.** Mọi thí nghiệm ở ×4. Chúng tôi mong đợi đánh đổi sẽ còn rõ rệt hơn ở các tỉ lệ cao hơn (×8, ×16) — ít pixel bằng chứng hơn cho mỗi pixel HR — nhưng không xác minh điều này.

### 7.5 Hạn chế

Chúng tôi không chạy SR dựa trên diffusion (SR3, LDM-SR) đã trở thành chế độ chính thứ ba từ 2023 và có lẽ nằm ở một điểm khác nữa trên đường cong nhận thức–méo. SRCNN chỉ huấn luyện trên CPU; tái-huấn-luyện Colab/Hetzner sẽ thắt chặt các con số. Pipeline suy giảm thực tế (`shared/degrade.py`) là xấp xỉ bốn-giai-đoạn, không phải pipeline bậc cao đầy đủ của BSRGAN/Real-ESRGAN; thí nghiệm bất tương xứng do đó đúng hướng nhưng không phải thực-tế-tối-tân. Không khoảng trống nào trong số này làm suy yếu luận điểm trung tâm — đánh đổi nhận thức–méo vững vàng đối với các lựa chọn thiết kế này — nhưng chúng sẽ làm báo cáo mạnh hơn.

---

## 8. Kết luận và hướng phát triển

### 8.1 Điều chúng tôi tìm thấy

Qua tám phương pháp SR × bốn benchmark × ba chỉ số × hai chế độ suy giảm, cùng mẫu hình tái diễn: *không phương pháp đơn nào thống trị*. ESRGAN thắng về nhận thức với biên rộng (cải thiện LPIPS 3–4×) và về méo khi nội dung test thích nghi (Set5, Urban100), nhưng thua PSNR/SSIM trước bicubic trên Set14 và BSD100. SRCNN thắng bicubic trên mọi chỉ số nhưng chỉ vừa phải (0.1–0.5 dB), và ở vững phía méo của đường cong. SwinIR — tham chiếu transformer — nằm giữa SRCNN và ESRGAN trên mặt phẳng nhận thức–méo: huấn luyện với mất mát pixel, nó thắng hoặc khớp PSNR ở mọi nơi mô hình mất mát pixel có thể thắng, trong khi cải thiện nhận thức so với SRCNN qua dung lượng mô hình thuần tuý. Nearest-neighbour, baseline PSNR tệ nhất, thắng LPIPS một cách bất ngờ trên hai trong bốn tập — một nhắc nhở hữu ích rằng các chỉ số nhận thức học được thưởng các tính chất khác với chỉ số khoảng cách của con người.

Thí nghiệm bất tương xứng suy giảm làm rõ điểm: các con số benchmark học thuật kém của Real-ESRGAN là tạo tác của bất tương xứng huấn luyện-test, không phải điểm yếu kiến trúc. Báo cáo mô hình trên một benchmark cố định một cách hệ thống thưởng các mô hình mà suy giảm huấn luyện tình cờ khớp với benchmark.

Kết luận đầu trang: *phương pháp SR "tốt nhất" là một hàm của chỉ số, phân phối test, và ngân sách tính toán*. Không có một xếp hạng đơn. Các bảng PSNR/SSIM trong các bài báo SR hữu ích nhưng không hoàn chỉnh; chúng nên được đọc cùng một chỉ số nhận thức (LPIPS) và lý tưởng là một lưu ý bất tương xứng suy giảm.

### 8.2 Hướng phát triển

Các mở rộng có giá trị nhất, theo thứ tự ảnh-hưởng-trên-nỗ-lực:

1. **Huấn luyện SRCNN đến hội tụ.** Công thức CPU 10 epoch bán không đúng giá kiến trúc lẽ 0.5–1 dB. Một lần chạy đúng trên Colab/Hetzner (1–2 giờ GPU) sẽ đóng khoảng cách.
2. **SR dựa trên diffusion (SR3, LDM-SR).** Một điểm khác trên đường cong nhận thức–méo, có thể thống trị ESRGAN về nhận thức mà không mất nhiều PSNR. Trở thành tham chiếu SOTA mới.
3. **Tập test thực tế (RealSR, DRealSR).** Chuyển từ LR thực tế tổng hợp sang cặp LR–HR thực sự chụp bằng máy ảnh. Sẽ thay đổi mô hình nào thắng, theo cách cung cấp thông tin.
4. **SR có nhận thức bất định.** Use case pháp y từ §1.3 cần một mô hình SR đánh dấu các vùng ảo giác. Không phương pháp nào của chúng tôi làm điều này; đây là hướng nghiên cứu mở với tầm quan trọng thực tế.

Luận điểm của báo cáo — chọn chỉ số, chọn phương pháp — khó có khả năng thay đổi với bất kỳ mở rộng nào trong số này. Chúng sẽ tinh chỉnh bản đồ thực nghiệm, không vẽ lại nó.

---

## 9. Tài liệu tham khảo

1. **Blau, Y., Michaeli, T.** (2018). *The Perception-Distortion Tradeoff*. CVPR. — Chỗ neo lý thuyết của báo cáo này. Thiết lập tính bất khả của việc đồng thời tối thiểu hoá mất mát nhận thức và méo.
2. **Dong, C., Loy, C. C., He, K., Tang, X.** (2014). *Learning a Deep Convolutional Network for Image Super-Resolution*. ECCV. — Bài báo SRCNN gốc.
3. **Ledig, C. và cộng sự** (2017). *Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network*. CVPR. — SRGAN; SR dựa trên GAN đầu tiên.
4. **Wang, X. và cộng sự** (2018). *ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks*. ECCVW. — ESRGAN; mô hình chúng tôi benchmark.
5. **Wang, X. và cộng sự** (2021). *Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data*. ICCVW. — Real-ESRGAN; mô hình trong thí nghiệm bất tương xứng của chúng tôi.
6. **Liang, J. và cộng sự** (2021). *SwinIR: Image Restoration Using Swin Transformer*. ICCVW. — SR transformer; được đề cập để đầy đủ, không được benchmark.
7. **Zhang, R., Isola, P., Efros, A. A., Shechtman, E., Wang, O.** (2018). *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric*. CVPR. — Định nghĩa LPIPS.
8. **Wang, Z., Bovik, A. C., Sheikh, H. R., Simoncelli, E. P.** (2004). *Image Quality Assessment: From Error Visibility to Structural Similarity*. TIP. — Định nghĩa SSIM.
9. **Keys, R. G.** (1981). *Cubic Convolution Interpolation for Digital Image Processing*. IEEE TASSP. — Nhân bicubic được dùng ở mọi nơi trong SR.
10. **Mittal, A., Soundararajan, R., Bovik, A. C.** (2013). *Making a "Completely Blind" Image Quality Analyzer*. IEEE SPL. — Chỉ số không-tham-chiếu NIQE (đề cập, không dùng).
11. **Agustsson, E., Timofte, R.** (2017). *NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study*. CVPRW. — Tập dữ liệu DIV2K.
12. **Bevilacqua, M., Roumy, A., Guillemot, C., Morel, M.-L. A.** (2012). *Low-Complexity Single-Image Super-Resolution based on Nonnegative Neighbor Embedding*. BMVC. — Benchmark Set5.
13. **Zeyde, R., Elad, M., Protter, M.** (2010). *On Single Image Scale-Up Using Sparse-Representations*. International Conference on Curves and Surfaces. — Benchmark Set14.
14. **Martin, D., Fowlkes, C., Tal, D., Malik, J.** (2001). *A Database of Human Segmented Natural Images and its Application to Evaluating Segmentation Algorithms and Measuring Ecological Statistics*. ICCV. — Tập dữ liệu BSD nguồn cho BSD100.
15. **Huang, J.-B., Singh, A., Ahuja, N.** (2015). *Single Image Super-Resolution from Transformed Self-Exemplars*. CVPR. — Benchmark Urban100.
16. **Cai, J., Zeng, H., Yong, H., Cao, Z., Zhang, L.** (2019). *Toward Real-World Single Image Super-Resolution: A New Benchmark and a New Model*. ICCV. — Tập dữ liệu RealSR (tham chiếu cho hướng phát triển).
17. **Wang, X. và cộng sự** (2020). *BasicSR: Open-Source Image and Video Restoration Toolbox*. GitHub. — Framework dùng cho suy luận ESRGAN/Real-ESRGAN.
18. **Goodfellow, I. và cộng sự** (2014). *Generative Adversarial Nets*. NeurIPS. — Bài báo GAN nền tảng.
19. **Simonyan, K., Zisserman, A.** (2015). *Very Deep Convolutional Networks for Large-Scale Image Recognition*. ICLR. — VGG, dùng cho mất mát nhận thức trong ESRGAN.
20. **Krizhevsky, A., Sutskever, I., Hinton, G. E.** (2012). *ImageNet Classification with Deep Convolutional Neural Networks*. NeurIPS. — AlexNet, dùng làm backbone LPIPS.

---

## Phụ lục

### Phụ lục A. Phương sai theo ảnh

Các trung bình theo tập báo cáo trong Bảng 1 che dấu phương sai theo ảnh đáng kể. Bảng chỉ số đầy đủ theo ảnh được ghi vào `results/per_image_*.csv` bởi `eval.py --per-image`; các con số đại diện:

- Trên Set5 (n=5), PSNR theo ảnh cho ESRGAN trải dài từ 26.8 dB ("baby") đến 34.1 dB ("head") — khoảng cách 7.3 dB.
- Trên Urban100, độ lệch chuẩn của PSNR theo ảnh cho SRCNN ≈ 2.1 dB; cho ESRGAN ≈ 2.6 dB. Xếp hạng của cả hai phương pháp có thể lật trên các ảnh riêng lẻ.
- Phương sai LPIPS tương tự về mặt định tính — LPIPS ESRGAN của Set5 trải dài từ 0.04 đến 0.12.

Cho luận điểm nhận thức–méo, phương sai theo ảnh *không* phải vấn đề: khoảng cách giữa SRCNN (LPIPS ~0.4–0.7) và ESRGAN (~0.07–0.17) gấp nhiều lần độ lệch chuẩn theo ảnh, nên so sánh vững chắc với nhiễu theo một ảnh.

### Phụ lục B. Lệnh tái lập

Pipeline tái lập từ một checkout sạch trong năm lệnh:

```bash
# 1. Thiết lập môi trường Python (khuyến nghị: Python 3.12 + venv)
pip install -r requirements.txt
python scripts/patch_basicsr.py       # patch tương thích torchvision

# 2. Tải dữ liệu (DIV2K train+val + Set5/14/BSD100/Urban100)
bash download_data.sh                  # hoặc: python scripts/fetch_div2k.py (Windows)

# 3. Đăng ký ESRGAN và Real-ESRGAN đã huấn luyện sẵn
python scripts/register_esrgan_pretrained.py --model esrgan
python scripts/register_esrgan_pretrained.py --model realesrgan

# 4. Huấn luyện SRCNN (tuỳ chọn — pretrained v2 đã có trong repo)
python deeplearning/train.py --config deeplearning/configs/srcnn.yaml

# 5. Chạy benchmark đầy đủ + hình ảnh
python eval.py --all                                       # → results/benchmark*.{md,csv}
python scripts/merge_benchmark.py                          # → results/benchmark_final.{md,csv}
python scripts/degradation_mismatch.py --set Set5          # → results/degradation_mismatch.{md,csv}
python scripts/profile_methods.py                          # → results/profile.{md,csv}
python scripts/make_grids.py                               # → results/grids/*.png
python scripts/make_report_figures.py                      # → report/figures/F2,F3,F5.png

# Tuỳ chọn: chạy demo
python app.py --host 127.0.0.1 --port 7862                 # → http://127.0.0.1:7862
```

`--help` của mỗi script liệt kê đầy đủ tập tham số.

### Phụ lục C. Đặc tả môi trường

Các con số trong báo cáo này được sinh trên:

- **HĐH:** Windows 11 Home (10.0.22631)
- **Python:** 3.12
- **PyTorch:** 2.12 (chỉ CPU — không CUDA)
- **torchvision:** 0.27 (đã áp dụng patch tương thích BasicSR)
- **BasicSR:** 1.4.2
- **lpips:** mới nhất (trọng số backbone AlexNet tải về ở lần gọi đầu tiên)
- **Pillow:** 10.x
- **scikit-image:** cho SSIM
- **matplotlib:** 3.10 (hình ảnh)
- **Gradio:** 6.14 (demo)
- **CPU:** CPU laptop tiêu dùng cấp Intel, suy luận đơn luồng cho các đo độ trễ ở §5.5.

Tăng tốc GPU sẽ thay đổi các con số độ trễ ở §5.5 đáng kể (có thể nhanh hơn 30–100× cho ESRGAN) nhưng sẽ không thay đổi bất kỳ con số chất lượng nào — những cái đó là hàm tất định của đầu vào LR và trọng số mô hình.
