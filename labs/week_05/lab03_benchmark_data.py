
DOCUMENTS = [
    ("D01", "en",
     "Report a lost employee access card to building security."),

    ("D02", "id",
     "Laporkan kehilangan kartu akses karyawan kepada petugas keamanan."),

    ("D03", "en",
     "Visitors must return temporary access cards before leaving."),

    ("D04", "id",
     "Pengunjung wajib mengembalikan kartu akses sementara sebelum pulang."),

    ("D05", "en",
     "Submit annual leave requests through the HR portal."),

    ("D06", "id",
     "Pengajuan cuti tahunan dilakukan melalui portal HR."),

    ("D07", "en",
     "Remaining annual leave balances are displayed on employee payslips."),

    ("D08", "id",
     "Sisa saldo cuti tahunan dapat dilihat pada slip gaji karyawan."),

    ("D09", "en",
     "For duplicate payments, contact billing support with transaction receipts."),

    ("D10", "id",
     "Jika terjadi pembayaran ganda, hubungi layanan penagihan dengan bukti transaksi."),

    ("D11", "en",
     "Download payment receipts from the transaction history page."),

    ("D12", "id",
     "Unduh bukti pembayaran melalui halaman riwayat transaksi."),

    ("D13", "en",
     "If your home internet stops working, restart the router and contact technical support if the issue persists."),

    ("D14", "id",
     "Jika internet rumah terputus, nyalakan ulang router dan hubungi bantuan teknis jika masalah berlanjut."),

    ("D15", "en",
     "Change the Wi-Fi password through the router administration page."),

    ("D16", "id",
     "Ubah kata sandi Wi-Fi melalui halaman pengaturan router."),
]


QUERIES = [
    ("Q01", "en",
     "What should I do if my staff badge goes missing?",
     {"D01", "D02"}),

    ("Q02", "id",
     "Kartu akses kantor saya hilang, harus lapor ke siapa?",
     {"D01", "D02"}),

    ("Q03", "mixed",
     "Staff badge saya hilang, harus report ke mana?",
     {"D01", "D02"}),

    ("Q04", "en",
     "Where can I apply for my vacation days?",
     {"D05", "D06"}),

    ("Q05", "id",
     "Bagaimana cara mengajukan cuti tahunan?",
     {"D05", "D06"}),

    ("Q06", "mixed",
     "Mau submit annual leave lewat mana?",
     {"D05", "D06"}),

    ("Q07", "en",
     "I was charged twice for the same purchase.",
     {"D09", "D10"}),

    ("Q08", "id",
     "Saya tidak sengaja bayar tagihan dua kali.",
     {"D09", "D10"}),

    ("Q09", "mixed",
     "Ada double payment, harus contact siapa?",
     {"D09", "D10"}),

    ("Q10", "en",
     "My home broadband connection suddenly went down.",
     {"D13", "D14"}),

    ("Q11", "id",
     "Internet rumah tiba-tiba tidak bisa digunakan.",
     {"D13", "D14"}),

    ("Q12", "mixed",
     "Home internet down, bagaimana troubleshooting-nya?",
     {"D13", "D14"}),
]
