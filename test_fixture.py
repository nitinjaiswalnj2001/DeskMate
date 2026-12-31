"""Offline tests for generated inputs and one full simulated Console run."""
import base64,json,unittest,zlib
from deskmate import HERE,card

class Fixture(unittest.TestCase):
    def test_external(self):
        from external import History,Provider
        from unittest.mock import patch
        h=History()
        for n in ('blue','blue','green','blue','blue'):h.observe(card(n))
        self.assertEqual(h.frames,[card(x) for x in ('blue','green','blue')])
        h.clear()
        self.assertFalse(h.frames)
        with patch.object(Provider,'post',return_value={'capabilities':['completion']}):
            with self.assertRaises(ValueError):Provider('ollama','text-only',None)
        with self.assertRaises(ValueError):Provider('openai','unconfirmed',None)
        with patch.object(Provider,'post',return_value={'choices':[{'message':{'content':'A'}}]}) as post:
            model=Provider('openai','fixture',None,True)
            self.assertEqual(model.answer([card('red')],'Test'),'A')
            self.assertEqual(post.call_args.args[0],'/v1/chat/completions')
    def test_images(self):
        for name,channel in [('red',0),('green',1),('blue',2)]:
            png=card(name)
            self.assertEqual(len(png[:8]),8)
            self.assertEqual(png[12:16],b'IHDR')
            rgb=zlib.decompress(png[41:-16])
            self.assertEqual(len(rgb),288*1537)
            pos=144*1537+1+256*3
            color=rgb[pos:pos+3]
            self.assertEqual(color.index(max(color)),channel)
    def test_console(self):
        rows=json.loads((HERE/'outputs/mock.json').read_text())
        page=(HERE/'outputs/mock.html').read_text(encoding='utf8')
        self.assertEqual([r['id'] for r in rows],['red','green'])
        for r in rows:
            self.assertIn(base64.b64encode(card(r['id'])).decode(),page)
            self.assertEqual([u['pts'] for u in r['updates']],[0,500,1000,1500,2000]*2)
            for arm,expected in [('memory','A'),('reset','D'),('latest','A')]:
                v=r[arm]
                self.assertTrue(v['mock'])
                self.assertEqual(v['answer'],expected)
                self.assertIn('Assistant',v['display'])
                self.assertIn('[1 Live]',v['display'])
                self.assertIn(expected+' - ',v['display'])
if __name__=='__main__':unittest.main()
