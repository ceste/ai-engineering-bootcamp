DOCUMENTS = [
    {
        "id": "D01",
        "text": "Change your current password in account security settings."
    },
    {
        "id": "D02",
        "text": "If you forgot your password, request a reset link by email."
    },
    {
        "id": "D03",
        "text": "Change your six-digit payment PIN in the payment settings."
    },
    {
        "id": "D04",
        "text": "Accounts are temporarily locked after repeated failed login attempts."
    },
    {
        "id": "D05",
        "text": "If you were charged twice for a top-up, contact billing support for a refund."
    },
    {
        "id": "D06",
        "text": "A pending payment may take up to 24 hours to complete."
    },
    {
        "id": "D07",
        "text": "Approved refunds are returned to the original payment method."
    },
    {
        "id": "D08",
        "text": "If internet speeds are slow, restart the router and run a speed test."
    },
    {
        "id": "D09",
        "text": "If there is no internet connection, check the network cable and router."
    },
    {
        "id": "D10",
        "text": "A red optical signal indicator may indicate a fibre connection fault."
    },
    {
        "id": "D11",
        "text": "Jika lupa kata sandi, minta tautan reset melalui email."
    },
    {
        "id": "D12",
        "text": "Jika internet terputus, periksa kabel jaringan dan router."
    },
    {
        "id": "D13",
        "text": "Jika pembayaran terdebit dua kali, hubungi layanan tagihan untuk pengembalian dana."
    },
    {
        "id": "D14",
        "text": "Never share your one-time verification code with anyone."
    },
    {
        "id": "D15",
        "text": "Download your monthly invoice from the billing history page."
    }
]


QUERIES = [
    {
        "id": "Q01",
        "text": "How do I reset a forgotten password?",
        "qrels": {"D02": 2, "D11": 2}
    },
    {
        "id": "Q02",
        "text": "Where can I update my existing password?",
        "qrels": {"D01": 2}
    },
    {
        "id": "Q03",
        "text": "I was billed twice for one transaction.",
        "qrels": {"D05": 2, "D13": 2, "D07": 1}
    },
    {
        "id": "Q04",
        "text": "My internet is completely disconnected.",
        "qrels": {"D09": 2, "D12": 2, "D10": 1}
    },
    {
        "id": "Q05",
        "text": "Bagaimana cara mengatasi lupa kata sandi?",
        "qrels": {"D11": 2, "D02": 2}
    },
    {
        "id": "Q06",
        "text": "Pembayaran saya terpotong dua kali.",
        "qrels": {"D13": 2, "D05": 2, "D07": 1}
    },
    {
        "id": "Q07",
        "text": "Someone asked me to share my OTP.",
        "qrels": {"D14": 2}
    },
    {
        "id": "Q08",
        "text": "Where can I get my monthly bill?",
        "qrels": {"D15": 2}
    }
]