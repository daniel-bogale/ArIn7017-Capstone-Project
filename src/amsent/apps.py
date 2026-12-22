"""Google Play apps by Ethiopian companies or made for the Ethiopian market."""

APPS = {
    "finance": {
        "cn.tydic.ethiopay": "telebirr",
        "cn.tydic.ethiopartner": "telebirr partner",
        "com.combanketh.mobilebanking": "Commercial Bank of Ethiopia",
        "prod.cbe.birr": "CBEBirr Plus",
        "com.combanketh.ethiodirect": "EthioDirect",
        "com.boa.apollo": "Apollo (Bank of Abyssinia)",
        "com.boa.boaMobileBanking": "BoA Mobile",
        "com.dashen.dashensuperapp": "Dashen Bank",
        "com.sc.awashpay": "AwashBIRR Pro",
        "com.coopbankoromiasc.OLB": "CoopApp",
        "com.coopbankoromiasc.islamic.OnlineBanking": "Coop App Alhuda",
        "com.safarifone.agent.ebirr": "Ebirr Agent",
        "et.safaricom.mpesa.business": "M-PESA Business Ethiopia",
    },
    "telecom": {
        "com.ethiotelecom.myethiotel": "My Ethiotel",
        "com.easy.mobile.recharger.usingcamera.sami": "Etel",
    },
    "transport": {
        "com.multibrains.taxi.passenger.ridepassengeret": "RIDE",
        "com.multibrains.taxi.driver.ridepassengeret": "RIDE Driver",
        "com.feres.driver": "Feres Driver",
    },
    "commerce and jobs": {
        "et.jiji.app": "Jiji Ethiopia",
        "com.engocha.app": "Engocha",
        "com.foyat.apps": "Foyat",
    },
    "media and tools": {
        "com.ebs.android": "EBS play",
        "com.shalom.calendar": "Ethiopian Calendar (Shalom)",
        "com.nati.cal": "Ethiopian Calendar (Nati)",
        "air.EtCal": "Ethiopian Calendar (EtCal)",
        "tekeze.e": "Ethiopian Calendar (Tekeze)",
        "com.fynsystems.ae": "Amharic Tools",
    },
}

APP_NAMES = {app: name for group in APPS.values() for app, name in group.items()}
APP_SECTORS = {app: sector for sector, group in APPS.items() for app in group}
